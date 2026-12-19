###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Two chunks per pipeline rank (``primus_diffusion_pp.virtual_stages: 2``), single process: the micro-batch rule against torch's own
schedule constructor, every refusal of the combinations that are not wired, the engine choice, the chunks of a virtual rank (a
partition of the rank's parameters whose stages, composed in order across the ranks, equal the stock forward bit for bit) and the
setup log line that names the pipeline setup. The multi-process runs against the one-chunk engine are ``test_pp_virtual_cpu.py``."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    PipelineEngine,
    PpConfig,
    build_virtual_stage,
    pipeline_identity_line,
    validate_pp,
    virtual_stage_ids,
)
from primus.backends.diffusion.diffusers.distributed.pp_virtual import (  # noqa: E402
    PLACEMENT,
    VirtualPipelineEngine,
    engine_class,
    interleaved_accepts,
    interleaved_rounds,
)
from primus.backends.diffusion.diffusers.distributed.slice_engine import (  # noqa: E402
    CHUNKS_ATTR,
)
from primus.backends.diffusion.diffusers.distributed.slice_runner import (  # noqa: E402
    StageChunk,
    chunk_named_parameters,
    chunks_of_stages,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_pp_unit import (  # noqa: E402
    _inputs,
    _stock,
    _tiny,
)


def _validate(pp=2, pp_section=None, parallel=None, grad_accum=8, **kw):
    sections = {"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "1f1b", **(pp_section or {})}}
    if parallel:
        sections["primus_diffusion_parallel"] = parallel
    options.load(sections)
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


# ---------------------------------------------------------------- torch's micro-batch rule


@pytest.mark.parametrize("pp", [2, 3, 4, 8])
def test_the_micro_batch_rule_is_torchs_own_for_every_count(pp):
    """``interleaved_accepts`` is true exactly when torch's ``ScheduleInterleaved1F1B`` constructs (mock stages: its constructor builds
    and lowers the whole schedule and raises on a count it does not take)."""
    from torch.distributed.pipelining.schedules import ScheduleInterleaved1F1B

    def stage(i):
        return SimpleNamespace(
            group_size=pp, num_stages=2 * pp, group_rank=0, stage_index=i, submod=None, is_first=i == 0
        )

    for m in range(1, 4 * pp + 1):
        try:
            ScheduleInterleaved1F1B([stage(0), stage(pp)], m, loss_fn=lambda *a: None)
            takes = True
        except ValueError as exc:
            assert "multiple of the number of rounds" in str(exc), exc
            takes = False
        assert interleaved_accepts(pp, m) == takes, (pp, m)
        assert (interleaved_rounds(pp, m) > 1) == (m >= 2 * pp)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 6, 8, 10, 12])
def test_two_chunks_take_the_counts_torch_takes_also_below_pp_size(fresh_options, m):
    """M = 1 is accepted (the one-chunk 1F1B needs M >= pp and refuses it)."""
    _validate(pp=2, grad_accum=m)
    options.load({"primus_diffusion_pp": {"schedule": "1f1b"}})
    if m < 2:
        with pytest.raises(ValueError, match="gradient_accumulation_steps >= pp_size"):
            validate_pp(2, "zero3", 1, 1, False, False, m)


@pytest.mark.parametrize("pp,m,near", [(2, 5, "4, 6"), (2, 7, "6, 8"), (4, 9, "8, 10"), (4, 11, "10, 12")])
def test_a_micro_batch_count_torch_refuses_gets_a_clear_message_with_the_nearest_values(
    fresh_options, pp, m, near
):
    with pytest.raises(ValueError) as exc:
        _validate(pp=pp, grad_accum=m)
    msg = str(exc.value)
    assert "multiple of its number of rounds" in msg and f"M = {m}" in msg and f"use {near}" in msg, msg


# ---------------------------------------------------------------- what is not wired is refused


@pytest.mark.parametrize(
    "section,match",
    [
        ({"schedule": "gpipe"}, "schedule: gpipe"),
        ({"stage_metadata": "dynamic"}, "stage_metadata: dynamic"),
        ({"split": [1, 1, 1, 1]}, "split"),
        ({"first_stage_blocks": 2}, "first_stage_blocks"),
        ({"last_stage_blocks": 2}, "last_stage_blocks"),
        ({"balance": "cost"}, "balance"),
        (
            {"balance": "cost", "prologue_cost": 1.0, "epilogue_cost": 1.0},
            "prologue_cost, epilogue_cost, balance",
        ),
        ({"virtual_stages": 3}, "virtual_stages: 3 is not supported yet"),
    ],
)
def test_each_unwired_combination_with_two_chunks_is_a_setup_error(fresh_options, section, match):
    with pytest.raises(ValueError, match=match):
        _validate(pp_section=section)


def test_the_interleaved_name_is_not_a_schedule_value(fresh_options):
    """The interleaved 1F1B is ``schedule: 1f1b`` with ``virtual_stages: 2`` (no ``interleaved`` value); ``zbv`` and ``dualpipev`` are
    schedule values (``test_pp_dualpipev_unit.py``)."""
    for name in ("interleaved", "zero_bubble", "interleaved_1f1b"):
        options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": name}})
        with pytest.raises(ValueError, match="schedule must be one of"):
            PpConfig.from_options()


def test_hybrid_sharding_and_a_checkpoint_or_export_are_refused_with_two_chunks(fresh_options):
    with pytest.raises(ValueError, match="hybrid sharding"):
        _validate(dp_replicate=2)
    with pytest.raises(ValueError, match="a checkpoint or export"):
        _validate(checkpoints=True)
    _validate(dp_replicate=1, checkpoints=False)


@pytest.mark.parametrize(
    "section,match",
    [
        ({"record_pipeline": "/tmp/p_{pp_rank}_{dp_rank}_{step}.pt"}, "record_pipeline"),
        ({"record_actions": "/tmp/a_{pp_rank}_{dp_rank}.jsonl"}, "record_actions"),
        ({"record_warmup_steps": 0}, "record_warmup_steps"),
    ],
)
def test_the_recording_keys_are_refused_with_two_chunks(fresh_options, section, match):
    """The interleaved schedule's ``_build_schedule`` does not attach the recorder, so a recording key would be accepted and then
    record nothing (or crash): refused at setup, by ``validate_virtual`` (``validate_pp`` alone accepts the keys for the one-chunk
    engine)."""
    with pytest.raises(ValueError, match=rf"virtual_stages: 2 is not supported yet with .*{match}"):
        _validate(pp_section=section)
    options.load({"primus_diffusion_pp": {"virtual_stages": 1, "schedule": "1f1b", **section}})
    validate_pp(2, "zero3", 1, 1, False, False, 8)  # the one-chunk engine takes them


def test_a_blank_recording_path_is_off_and_not_refused(fresh_options):
    _validate(pp_section={"record_actions": "", "record_pipeline": ""})


def test_an_explicit_no_reshard_units_is_refused_with_two_chunks(fresh_options):
    """The indices of ``no_reshard_units`` would apply to each chunk's own wrap units (``-1`` = each chunk's last unit), not to the
    model's: refused when the user sets it. The perf policy's own default (not explicit) is kept."""
    with pytest.raises(ValueError, match="no_reshard_units"):
        _validate(parallel={"no_reshard_units": [-1]})
    _validate()  # unset: accepted
    options.inject(
        "primus_diffusion_parallel.no_reshard_units", [-1]
    )  # the policy's default is not an explicit value
    validate_pp(2, "zero3", 1, 1, False, False, 8)


def test_the_predict_guard_of_the_models_covers_the_chunks_of_a_virtual_rank():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    for cls in (PrimusWanTransformer, PrimusNucleusMoEImageTransformer):
        for holder in (SimpleNamespace(pp_stages=(0, 2)), SimpleNamespace(pp_stage=(0, 2))):
            with pytest.raises(RuntimeError, match="cannot predict on its own"):
                cls.predict(holder, None, None, None)


def test_both_engines_share_one_chunk_class_one_shard_hook_and_one_stage_predicate(fresh_options):
    """The slice's ``StageChunk`` / ``SliceShardBuildHook`` / ``is_slice_stage`` serve the two-chunk engine too (no copy in
    ``pp_virtual``)."""
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.distributed import fsdp, pp_virtual
    from primus.backends.diffusion.diffusers.distributed import slice_engine as se
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()
    model = _rank_model(0)
    assert all(type(c) is StageChunk for c in getattr(model, CHUNKS_ATTR))
    assert fsdp.is_slice_stage(model)
    assert not any(
        hasattr(pp_virtual, n) for n in ("PipelineChunk", "VirtualShardBuildHook", "pipeline_chunks")
    )
    shard_hooks = [
        h
        for h in extension_points.model_build_hooks
        if h.name.startswith("pipeline_") and h.name.endswith("fsdp")
    ]
    assert [type(h) for h in shard_hooks] == [se.SliceShardBuildHook]


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(cp=2), "context parallelism"),
        (dict(tp=2), "tensor parallelism"),
        (dict(sharding="ddp"), "sharding: ddp"),
        (dict(sharding="zero1"), "sharding: zero1"),
        (dict(quantized=True), "low-precision"),
        (dict(lora=True), "LoRA"),
        (dict(objective="dpo"), "dpo"),
        (dict(data_source="online"), "data.source: online"),
    ],
)
def test_the_refusals_every_pipeline_has_hold_with_two_chunks(fresh_options, kw, match):
    with pytest.raises(ValueError, match=match):
        _validate(**kw)


@pytest.mark.parametrize(
    "section,match",
    [
        ({"primus_diffusion_compile": {"enable": True}}, "compile"),
        ({"primus_diffusion_validation": {"every_n_steps": 10}}, "validation sampling"),
        ({"primus_diffusion_data": {"drop_last": False}}, "drop_last: false"),
        (
            {
                "primus_diffusion_parallel": {
                    "keep_self_attention_outputs": True,
                    "activation_checkpointing": True,
                }
            },
            "keep_",
        ),
    ],
)
def test_the_option_driven_refusals_hold_with_two_chunks(fresh_options, section, match):
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "1f1b"}, **section})
    with pytest.raises(ValueError, match=match):
        validate_pp(2, "zero3", 1, 1, False, False, 8)


def test_two_chunks_without_pipeline_parallelism_are_refused(fresh_options):
    options.load({"primus_diffusion_pp": {"virtual_stages": 2}})
    with pytest.raises(ValueError, match="set without pipeline parallelism"):
        validate_pp(1, "zero3", 1, 1, False, False, 8)


def test_the_trainer_passes_the_checkpoint_and_hybrid_asks_to_the_refusal(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load(
        {"primus_diffusion_pp": {"virtual_stages": 2}, "primus_diffusion_parallel": {"sharding": "zero3"}}
    )
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)

    def args(**training):
        return SimpleNamespace(
            sections={
                "parallelism": {"pp_size": 2, "dp_replicate": training.pop("dp_replicate", 1)},
                "training": {"gradient_accumulation_steps": 8, **training},
                "data": {"source": "synthetic_latents"},
                "checkpoint": {"final_save": False},
            }
        )

    trainer._validate_pp(args())  # no checkpoint, no export: accepted
    with pytest.raises(ValueError, match="a checkpoint or export"):
        trainer._validate_pp(args(save_steps=10))
    with pytest.raises(ValueError, match="a checkpoint or export"):
        trainer._validate_pp(
            SimpleNamespace(
                sections={
                    "parallelism": {"pp_size": 2},
                    "training": {"gradient_accumulation_steps": 8, "output_dir": "/x"},
                    "data": {"source": "synthetic_latents"},
                }
            )
        )  # final_save defaults to true
    with pytest.raises(ValueError, match="hybrid sharding"):
        trainer._validate_pp(args(dp_replicate=2))
    options.load(
        {
            "primus_diffusion_pp": {"virtual_stages": 2},
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_export": {},
        }
    )
    with pytest.raises(ValueError, match="a checkpoint or export"):
        trainer._validate_pp(args())


def test_resuming_from_a_checkpoint_is_refused_at_setup_with_two_chunks(fresh_options):
    with pytest.raises(
        ValueError, match=r"not supported yet with resuming from a checkpoint \(out/step_4 is complete"
    ):
        _validate(resume_from="out/step_4")
    _validate(resume_from=None)
    options.load({"primus_diffusion_pp": {"virtual_stages": 1, "schedule": "1f1b"}})
    validate_pp(2, "zero3", 1, 1, False, False, 8, resume_from="out/step_4")  # the one-chunk engine resumes


def test_the_trainer_refuses_a_resume_from_a_complete_checkpoint_of_the_output_dir(fresh_options, tmp_path):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load(
        {"primus_diffusion_pp": {"virtual_stages": 2}, "primus_diffusion_parallel": {"sharding": "zero3"}}
    )
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)

    def args(resume=None):
        checkpoint = {"final_save": False, **({} if resume is None else {"resume": resume})}
        return SimpleNamespace(
            sections={
                "parallelism": {"pp_size": 2},
                "training": {"gradient_accumulation_steps": 8, "output_dir": str(tmp_path)},
                "data": {"source": "synthetic_latents"},
                "checkpoint": checkpoint,
            }
        )

    trainer._validate_pp(args())  # an empty output directory
    (tmp_path / "step_3").mkdir()  # written but not complete: the loop does not resume from it
    trainer._validate_pp(args())
    (tmp_path / "step_2").mkdir()
    (tmp_path / "step_2" / "COMPLETE").touch()
    with pytest.raises(ValueError, match=r"resuming from a checkpoint \(.*step_2 is complete"):
        trainer._validate_pp(args())
    with pytest.raises(ValueError, match="resuming from a checkpoint"):
        trainer._validate_pp(args(resume=True))
    trainer._validate_pp(args(resume=False))
    options.load(
        {"primus_diffusion_pp": {"schedule": "1f1b"}, "primus_diffusion_parallel": {"sharding": "zero3"}}
    )
    trainer._validate_pp(args())  # one chunk per rank resumes


def test_the_vpp_worker_has_a_device_argument_and_a_gpu_smoke_of_real_wan_cases(monkeypatch, capsys):
    from tests.unit_tests.backends.diffusion.diffusers.distributed import vpp_worker

    assert set(vpp_worker.GPU_SMOKE) <= set(vpp_worker.CASES)
    assert all(vpp_worker.CASES[c]["model"] == "wan" for c in vpp_worker.GPU_SMOKE)
    with pytest.raises(SystemExit):  # an unknown case is an argument error
        vpp_worker.main(["--device", "cpu", "no_such_case"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert vpp_worker.main(["--device", "cuda", "--cases", "wan_pp2,wan_pp4"]) == 0  # no GPU: skipped, named
    out = capsys.readouterr().out
    assert "SKIP wan_pp2: needs 4 GPUs, 0 visible" in out and "SKIP wan_pp4: needs 8 GPUs, 0 visible" in out
    assert "failed=[]" in out


def test_the_engine_class_follows_virtual_stages(fresh_options):
    assert engine_class(PpConfig()) is PipelineEngine
    assert engine_class(PpConfig(virtual_stages=2)) is VirtualPipelineEngine


def test_a_checkpoint_export_or_resume_on_two_chunks_is_refused_at_the_engine_too():
    eng = VirtualPipelineEngine.__new__(VirtualPipelineEngine)
    for call in (
        lambda: eng.save_checkpoint("x"),
        lambda: eng.load_checkpoint("x"),
        lambda: eng.get_per_tensor_param(),
        lambda: eng.save_pretrained("x"),
    ):
        with pytest.raises(NotImplementedError, match="not supported yet"):
            call()


# ---------------------------------------------------------------- the setup line in the log


def test_the_identity_line_names_pp_chunks_schedule_and_world():
    one = pipeline_identity_line(2, PpConfig(), 8)
    two = pipeline_identity_line(2, PpConfig(virtual_stages=2), 8)
    assert "pp_size 2 virtual_stages 1 stages 2 schedule 1f1b (1f1b) world 8" in one
    assert "pp_size 2 virtual_stages 2 stages 4 schedule 1f1b (interleaved 1f1b) world 8" in two


# ---------------------------------------------------------------- the chunks of a virtual rank


def _rank_model(rank, pp=2, seed=0, layers=4):
    model = _tiny(layers=layers, seed=seed)
    cfg = PpConfig(virtual_stages=2)
    model = build_virtual_stage(model, pp, 2, rank, cfg=cfg, schedule="looped")
    setattr(
        model,
        CHUNKS_ATTR,
        chunks_of_stages(model, virtual_stage_ids(pp, 2, rank, PLACEMENT), 2 * pp, "this rank"),
    )
    return model


def test_a_virtual_rank_keeps_the_looped_stages_and_its_chunks_partition_its_parameters():
    for rank in (0, 1):
        model = _rank_model(rank)
        chunks = getattr(model, CHUNKS_ATTR)
        assert model.pp_stages == (rank, rank + 2) and [c.stage for c in chunks] == [rank, rank + 2]
        assert [c.first for c in chunks] == [rank == 0, False] and [c.last for c in chunks] == [
            False,
            rank == 1,
        ]
        mine = {id(p) for c in chunks for p in c.parameters()}
        assert mine == {id(p) for p in model.parameters()}, "the chunks hold exactly the rank's parameters"
        sizes = [sum(1 for _ in c.parameters()) for c in chunks]
        assert all(sizes) and sum(sizes) == sum(1 for _ in model.parameters())
        full = {n for n, _ in _tiny().named_parameters()}
        assert {
            n for n, _ in chunk_named_parameters(chunks)
        } <= full, "chunk names map back to the full model's"


def test_the_stages_composed_in_order_across_the_ranks_equal_the_stock_forward_bit_for_bit():
    models = {r: _rank_model(r) for r in (0, 1)}
    chunk = {c.stage: c for m in models.values() for c in getattr(m, CHUNKS_ATTR)}
    latents, sigma, cond = _inputs()
    ref = _tiny()  # the same seed: the same weights as the rank models'
    stock = _stock(ref, latents, sigma, cond)
    plan = models[0].pp_plan()
    carry = plan.first_args(models[0], latents, sigma, cond)
    for stage in range(4):
        carry = chunk[stage](*carry, shape=tuple(latents.shape))
        assert isinstance(carry, tuple) == (stage < 3)
    assert torch.equal(carry, stock)


def test_binding_points_the_models_bare_parameter_at_the_chunks_entry():
    model = _rank_model(1)  # rank 1 holds the last stage: the epilogue table is a bare parameter of the model
    last = getattr(model, CHUNKS_ATTR)[-1]
    assert last._bare == {"scale_shift_table": "_own_scale_shift_table"}
    swapped = torch.nn.Parameter(last._parameters["_own_scale_shift_table"].detach().clone())
    last._parameters["_own_scale_shift_table"] = swapped  # what FSDP2 does when it shards or gathers the root
    assert model.scale_shift_table is not swapped
    last.bind_parameters()
    assert model.scale_shift_table is swapped
    assert last.model_name("_own_scale_shift_table") == "scale_shift_table"


def test_chunks_of_the_wrong_rank_or_a_model_that_is_already_a_stage_are_refused():
    model = _tiny()
    model = build_virtual_stage(model, 2, 2, 0, cfg=PpConfig(virtual_stages=2), schedule="looped")
    with pytest.raises(ValueError, match="the model keeps the stages"):
        chunks_of_stages(model, virtual_stage_ids(2, 2, 1, PLACEMENT), 4, "this rank")
    with pytest.raises(ValueError, match="already a pipeline stage"):
        build_virtual_stage(model, 2, 2, 0, cfg=PpConfig(virtual_stages=2), schedule="looped")
