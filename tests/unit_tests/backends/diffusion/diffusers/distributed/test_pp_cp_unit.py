###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Pipeline parallelism x context parallelism, single process: which models may run it, the refusals that stay, the per-CP-rank record
paths and replay recording, the CP plan of a stage that was trimmed first, and the stage entry's input checks. The model-free parts import
no diffusers (they run wherever torch does); the Nucleus parts skip without it. The multi-process cases are ``test_pp_cp_cpu.py``."""

import types

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.attention.cp import stage_plan  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    action_record as ar,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_runner as sr,
)
from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
    ParallelMesh,
)
from primus.backends.diffusion.diffusers.distributed.pp import validate_pp  # noqa: E402
from primus.backends.diffusion.diffusers.interface import (  # noqa: E402
    Capabilities,
    PpPlan,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)

VIRTUAL = dict(
    pp=2,
    V=1,
    rank=1,
    schedule="1f1b",
    microbatches=4,
    neighbours={"mode": "replay", "path": "rec_{pp_rank}_{dp_rank}_{cp_rank}_s{step}.pt"},
    timing="free",
)


@pytest.fixture(autouse=True)
def _clean_options():
    options.reset_for_tests()
    yield
    options.reset_for_tests()


def _validate(pp=2, **kw):
    base = dict(
        sharding="zero3", cp=1, tp=1, lora=False, quantized=False, grad_accum=4, objective="flow_matching"
    )
    base.update(kw)
    return validate_pp(pp, **base)


# ------------------------------------------------------------------------------------------------ which models may run PP x CP


def test_pp_cp_is_a_capability_no_model_has_by_default():
    assert Capabilities().pp_cp is False
    assert Capabilities(pp=True, cp=True).pp_cp is False
    plan = PpPlan(blocks="b", prologue=(), epilogue=(), forward=None, first_args=None)
    assert plan.check_inputs is None


def test_the_pp_refusal_of_context_parallelism_stays_unless_the_model_declares_pp_cp():
    options.load({"primus_diffusion_parallel": {"sharding": "zero3"}})
    with pytest.raises(ValueError, match="refused with context parallelism .*sp_size 2"):
        _validate(cp=2)
    with pytest.raises(ValueError, match="Capabilities.pp_cp"):
        _validate(cp=2, pp_cp=False)
    _validate(cp=2, pp_cp=True)  # the model's declaration is the one thing that lets it through
    _validate(cp=1, pp_cp=True)


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(tp=2), "tensor parallelism"),
        (dict(sharding="ddp"), "sharding: ddp"),
        (dict(quantized=True), "low-precision"),
        (dict(lora=True), "LoRA"),
        (dict(grad_accum=1), "gradient_accumulation_steps >= pp_size"),
    ],
)
def test_pp_cp_lifts_only_the_cp_refusal(kw, match):
    options.load({"primus_diffusion_parallel": {"sharding": "zero3"}})
    with pytest.raises(ValueError, match=match):
        _validate(cp=2, pp_cp=True, **kw)


def test_pp_cp_refuses_dynamic_stage_metadata_with_the_token_choice_router(monkeypatch):
    """The token-choice metadata probe under PP x CP: a dynamic-metadata PP x CP run with the token-choice router has no CPU run, so it
    stays refused; the static metadata (the default), a dynamic one without context parallelism and a dynamic one with the
    expert-choice router (the default) are not refused by this check."""
    from torch.distributed import pipelining

    class WithApi:
        def register_forward_context(self, factory):
            """the registration the token-choice gates need"""

    monkeypatch.setattr(pipelining, "PipelineStage", WithApi)  # so only the PP x CP check is in play
    parallel = {"primus_diffusion_parallel": {"sharding": "zero3"}}
    token_choice = {"primus_diffusion_moe": {"router": "token_choice"}}
    dynamic = {"primus_diffusion_pp": {"stage_metadata": "dynamic"}}
    options.load({**parallel, **dynamic, **token_choice})
    with pytest.raises(
        ValueError, match=r"context parallelism .*sp_size 2.*stage_metadata: dynamic.*router: token_choice"
    ):
        _validate(cp=2, pp_cp=True)
    _validate(cp=1, pp_cp=True)
    options.reset_for_tests()
    options.load({**parallel, "primus_diffusion_pp": {"stage_metadata": "static"}, **token_choice})
    _validate(cp=2, pp_cp=True)
    options.reset_for_tests()
    options.load({**parallel, **dynamic})  # the expert-choice router (the default): not refused by this check
    _validate(cp=2, pp_cp=True)


def _load_slice(**virtual):
    options.load(
        {"primus_diffusion_pp": {"virtual": dict(VIRTUAL, **virtual)}, "primus_diffusion_parallel": {}}
    )


def test_a_cp_slice_is_accepted_only_for_a_pp_cp_model_at_the_degree_of_its_own_run():
    _load_slice(cp=2)
    validate_pp(1, "zero3", 2, 1, lora=False, quantized=False, grad_accum=4, pp_cp=True)
    with pytest.raises(ValueError, match=r"context parallelism .* is not supported yet"):
        validate_pp(1, "zero3", 2, 1, lora=False, quantized=False, grad_accum=4, pp_cp=False)
    with pytest.raises(ValueError, match=r"virtual\.cp \(2\) must equal parallelism\.sp_size \(4\)"):
        validate_pp(1, "zero3", 4, 1, lora=False, quantized=False, grad_accum=4, pp_cp=True)
    _load_slice()  # virtual.cp 1 against a CP run, and the reverse
    with pytest.raises(ValueError, match=r"virtual\.cp \(1\) must equal parallelism\.sp_size \(2\)"):
        validate_pp(1, "zero3", 2, 1, lora=False, quantized=False, grad_accum=4, pp_cp=True)
    _load_slice(cp=2)
    with pytest.raises(ValueError, match=r"virtual\.cp \(2\) must equal parallelism\.sp_size \(1\)"):
        validate_pp(1, "zero3", 1, 1, lora=False, quantized=False, grad_accum=4, pp_cp=True)
    _load_slice()
    validate_pp(1, "zero3", 1, 1, lora=False, quantized=False, grad_accum=4, pp_cp=True)


def test_a_cp_slice_keeps_traffic_replayed_timing_and_emulated_replicas_refused():
    """The merge of the traffic / timing / replica slice (which refuses context parallelism outright) with the slice's CP support (which
    refuses those three outright): with ``cp > 1`` they stay refused, without it they are accepted as before.
    """

    def validate(cp):
        validate_pp(1, "zero3", cp, 1, lora=False, quantized=False, grad_accum=4, pp_cp=True)

    _load_slice(cp=2)
    validate(2)  # replay neighbours, free timing, one replica: accepted
    _load_slice(cp=2, rank=0, neighbours={"mode": "synthetic"})
    validate(2)
    for virtual, match in (
        (
            dict(rank=0, neighbours="traffic"),
            r"neighbours: traffic with context parallelism .* is not supported yet",
        ),
        (dict(timing="replay"), r"timing: replay with context parallelism .* is not supported yet"),
        (dict(dp_replicas=2), r"dp_replicas: 2 with context parallelism .* is not supported yet"),
    ):
        _load_slice(cp=2, **virtual)
        with pytest.raises(ValueError, match=match):
            validate(2)
        _load_slice(**virtual)  # the same slice without context parallelism
        validate(1)


# ------------------------------------------------------------------------------------------------ the record paths and the recording


def test_the_cp_rank_is_the_rank_s_position_in_its_cp_group():
    dims = ParallelDims(dp_replicate=1, dp_shard=1, cp=2, tp=1, pp=2)
    assert [ParallelMesh(dims, None, r).cp_rank for r in range(4)] == [0, 1, 0, 1]
    dims = ParallelDims(dp_replicate=1, dp_shard=2, cp=2, tp=1, pp=1)
    assert [ParallelMesh(dims, None, r).cp_rank for r in range(4)] == [0, 1, 0, 1]
    assert [ParallelMesh(dims, None, r).dp_rank for r in range(4)] == [0, 0, 1, 1]


def test_the_record_paths_are_filled_per_cp_rank_and_a_path_shared_by_cp_ranks_is_refused():
    got = ar.resolve_path(
        "a_{pp_rank}_{dp_rank}_{cp_rank}", "record_actions", 1, 0, 2, 1, cp_rank=1, cp_size=2
    )
    assert got == "a_1_0_1"
    with pytest.raises(
        ValueError, match=r"is shared by the 2 ranks it varies over: put \{cp_rank\} in the path"
    ):
        ar.resolve_path("a_{pp_rank}", "record_actions", 1, 0, 2, 1, cp_rank=1, cp_size=2)
    # without CP the token is optional, and a run without it resolves as before
    assert ar.resolve_path("a_{pp_rank}_{dp_rank}", "record_actions", 1, 0, 2, 2) == "a_1_0"
    assert ar.resolve_path("a_{pp_rank}_{cp_rank}", "record_actions", 1, 0, 2, 1) == "a_1_0"
    got = ar.resolve_path(
        "a_{pp_rank}_{cp_rank}_s{step}.pt",
        "record_pipeline",
        1,
        0,
        2,
        1,
        keep=("step",),
        cp_rank=1,
        cp_size=2,
    )
    assert got == "a_1_1_s{step}.pt" and got.format(step=3) == "a_1_1_s3.pt"
    with pytest.raises(ValueError, match=r"only \{pp_rank\}, \{dp_rank\}, \{cp_rank\}"):
        ar.resolve_path("a_{host}", "record_actions", 0, 0, 1, 1)


def _fake_mesh(cp_size, cp_rank=0, dp_size=1):
    dims = types.SimpleNamespace(ep=1, pp=2, cp=cp_size)
    return types.SimpleNamespace(dp_rank=0, dp_size=dp_size, dims=dims, pp_rank=0, cp_rank=cp_rank)


def test_the_engine_records_name_the_cp_rank_in_the_header_and_in_the_recording(tmp_path):
    cfg = ar.RecordConfig(
        actions=str(tmp_path / "a_{pp_rank}_{cp_rank}.jsonl"),
        warmup_steps=0,
        pipeline=str(tmp_path / "p_{pp_rank}_{cp_rank}_s{step}.pt"),
    )
    rec = ar.EngineRecords(cfg, _fake_mesh(2, cp_rank=1), 0, 2, 4, "cpu", "engine")
    assert rec.cp == 2 and rec.pipeline_path == str(tmp_path / "p_0_1_s{step}.pt")
    header = (tmp_path / "a_0_1.jsonl").read_text().splitlines()[0]
    assert '"cp": 2' in header and '"cp_rank": 1' in header
    # a run without CP writes the header it always wrote
    plain = ar.EngineRecords(
        ar.RecordConfig(actions=str(tmp_path / "plain_{pp_rank}.jsonl"), warmup_steps=0),
        _fake_mesh(1),
        0,
        2,
        4,
        "cpu",
        "engine",
    )
    assert '"cp"' not in (tmp_path / "plain_0.jsonl").read_text().splitlines()[0] and plain.cp == 1
    with pytest.raises(ValueError, match=r"put \{cp_rank\} in the path"):
        ar.EngineRecords(
            ar.RecordConfig(actions=str(tmp_path / "shared_{pp_rank}.jsonl"), warmup_steps=0),
            _fake_mesh(2),
            0,
            2,
            4,
            "cpu",
            "engine",
        )


def test_a_recording_keeps_the_cp_size_it_was_taken_at_and_an_older_file_has_none(tmp_path):
    rec = sr.Recording(2, 1, 1, "1f1b", 4, {(1, 0): (torch.ones(2),)}, {}, 1.0, step=3, dp_size=1, ep=2, cp=2)
    rec.save(str(tmp_path / "r.pt"))
    back = sr.Recording.load(str(tmp_path / "r.pt"))
    assert (back.step, back.dp_size, back.ep, back.cp) == (3, 1, 2, 2)
    assert rec.snapshot(cpu=True).cp == 2
    old = sr.Recording(2, 1, 1, "1f1b", 4, {(1, 0): (torch.ones(2),)}, {}, 1.0)  # no layout recorded
    old.save(str(tmp_path / "old.pt"))
    assert sr.Recording.load(str(tmp_path / "old.pt")).cp is None


def _replay_engine(tmp_path, cp=1, cp_rank=0):
    from primus.backends.diffusion.diffusers.distributed import slice_engine as se

    engine = se.SliceEngine.__new__(se.SliceEngine)
    engine.config = types.SimpleNamespace(device="cpu")
    engine.slice_config = sr.SliceConfig.from_mapping(
        dict(
            VIRTUAL,
            cp=cp,
            neighbours={"mode": "replay", "path": str(tmp_path / "r_{pp_rank}_{cp_rank}_s{step}.pt")},
        )
    )
    engine._replay_path = None
    engine._pmesh = lambda: _fake_mesh(cp, cp_rank)
    return engine


def test_a_slice_replays_the_recording_of_its_own_cp_rank_and_refuses_another_cp_size(tmp_path):
    for cp_rank in (0, 1):
        sr.Recording(
            2, 1, 1, "1f1b", 4, {(1, 0): (torch.full((2,), float(cp_rank)),)}, {}, 1.0, 1, 1, 1, 2
        ).save(str(tmp_path / f"r_1_{cp_rank}_s1.pt"))
    got = [float(_replay_engine(tmp_path, 2, r)._recording_for(1).forward[(1, 0)][0][0]) for r in (0, 1)]
    assert got == [0.0, 1.0]  # each CP rank its own shard, not the same file
    with pytest.raises(ValueError, match="recorded at context-parallel size 2, this run has 1"):
        _replay_engine(tmp_path, 1, 0)._recording_for(1)
    # without {cp_rank} in the path the CP ranks would read one file
    engine = _replay_engine(tmp_path, 2, 0)
    engine.slice_config = sr.SliceConfig.from_mapping(
        dict(VIRTUAL, cp=2, neighbours={"mode": "replay", "path": str(tmp_path / "r_{pp_rank}_s{step}.pt")})
    )
    with pytest.raises(ValueError, match=r"put \{cp_rank\} in the path"):
        engine._recording_for(1)


def test_a_recording_without_a_context_parallel_size_counts_as_size_1(tmp_path):
    """A file without the field predates PP x CP (refused until then): it was taken without context parallelism."""
    for cp_rank in (0, 1):
        sr.Recording(2, 1, 1, "1f1b", 4, {(1, 0): (torch.ones(2),)}, {}, 1.0, 1, 1, 1, None).save(
            str(tmp_path / f"r_1_{cp_rank}_s1.pt")
        )
    assert sr.Recording.load(str(tmp_path / "r_1_0_s1.pt")).cp is None
    _replay_engine(tmp_path, 1, 0)._recording_for(1)  # at cp 1 it is accepted
    for cp_rank in (0, 1):
        with pytest.raises(ValueError, match="recorded at context-parallel size 1, this run has 2"):
            _replay_engine(tmp_path, 2, cp_rank)._recording_for(1)


# ------------------------------------------------------------------------------------------------ the plan of a stage that was trimmed first


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)


def _full_model(n=4):
    m = torch.nn.Module()
    m.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(n)])
    for name in ("pos_embed", "proj_out", "img_in"):
        setattr(m, name, torch.nn.Linear(2, 2))
    return m


def _stage_model(kept, first, last, n=4):
    """What ``pp.trim_to_stages`` leaves: the kept blocks in a ModuleDict under their full-model index, prologue / epilogue by stage."""
    m = _full_model(n)
    m.transformer_blocks = torch.nn.ModuleDict({str(i): m.transformer_blocks[i] for i in kept})
    if not first:
        del m.img_in
    if not last:
        del m.proj_out
    m.pp_stage = (0 if first else 1, 2)
    return m


PLAN = {
    "transformer_blocks.0": {"hidden_states": "split-image"},
    "transformer_blocks.*": {"encoder_hidden_states": "split-text"},
    "pos_embed": {0: "rope"},
    "proj_out": "gather",
}


def test_the_plan_of_a_full_model_is_returned_unchanged():
    assert stage_plan(_full_model(), PLAN) is PLAN


def test_a_stage_without_block_0_gets_no_image_split_and_the_text_split_on_the_blocks_it_kept():
    got = stage_plan(_stage_model([2, 3], first=False, last=True), PLAN)
    assert got == {
        "transformer_blocks.2": PLAN["transformer_blocks.*"],
        "transformer_blocks.3": PLAN["transformer_blocks.*"],
        "pos_embed": PLAN["pos_embed"],
        "proj_out": PLAN["proj_out"],
    }
    assert "transformer_blocks.0" not in got


def test_the_first_stage_keeps_the_image_split_and_loses_the_gather_it_does_not_own():
    got = stage_plan(_stage_model([0, 1], first=True, last=False), PLAN)
    # block 0 is named by its own key and by the ``*``: both splits end up on it, in one entry
    assert got["transformer_blocks.0"] == {**PLAN["transformer_blocks.0"], **PLAN["transformer_blocks.*"]}
    assert set(got) == {"transformer_blocks.0", "transformer_blocks.1", "pos_embed"}
    assert got["transformer_blocks.1"] == PLAN["transformer_blocks.*"]
    assert "proj_out" not in got


def test_two_entries_for_one_module_that_cannot_be_combined_are_refused():
    from primus.backends.diffusion.diffusers.attention.cp import (
        ContextParallelUnsupported,
    )

    m = _stage_model([0, 1], first=True, last=False)
    with pytest.raises(ContextParallelUnsupported, match="names 'transformer_blocks.0' twice"):
        stage_plan(m, {"transformer_blocks.0": {"x": 1}, "transformer_blocks.*": {"x": 2}})
    with pytest.raises(
        ContextParallelUnsupported, match="names 'transformer_blocks.1' twice"
    ):  # an entry that is no dict
        stage_plan(m, {"transformer_blocks.1": "gather", "transformer_blocks.*": {"x": 2}})


def test_a_wildcard_over_something_that_is_no_list_of_modules_is_refused():
    from primus.backends.diffusion.diffusers.attention.cp import (
        ContextParallelUnsupported,
    )

    m = _stage_model([2, 3], first=False, last=True)
    with pytest.raises(ContextParallelUnsupported, match="needs a list of modules"):
        stage_plan(m, {"pos_embed.*": {}})


# ------------------------------------------------------------------------------------------------ the slice runner at cp


@requires_torch_pipelining
def test_a_slice_whose_cp_differs_from_the_degree_its_model_was_hooked_at_is_refused():
    m = torch.nn.Module()
    m._parallel_config = types.SimpleNamespace(
        context_parallel_config=types.SimpleNamespace(ulysses_degree=4, ring_degree=1)
    )
    cfg = sr.SliceConfig.from_mapping(dict(pp=4, V=2, rank=1, microbatches=8, cp=2))
    with pytest.raises(ValueError, match=r"applied at degree 4, the slice's cp is 2"):
        sr.SliceRunner(cfg, m)
    plain = sr.SliceConfig.from_mapping(dict(pp=4, V=2, rank=1, microbatches=8, cp=1))
    with pytest.raises(ValueError, match=r"applied at degree 4, the slice's cp is 1"):
        sr.SliceRunner(plain, m)


# ------------------------------------------------------------------------------------------------ the Nucleus stage entry


def _nucleus():
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.models.nucleus_image import model as nm
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        nucleus_cp_worker as ncw,
    )

    return nm, ncw


def test_only_nucleus_declares_pp_cp_and_the_other_pipeline_models_keep_the_refusal():
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers import models, registry

    models.load_all()
    declared = {
        name: registry.capabilities_of(registry.get_by_name(name).primus_cls)
        for name in registry.registered_names()
    }
    assert {n for n, c in declared.items() if c.pp_cp} == {"nucleus_moe"}
    assert all(c.pp and c.cp for n, c in declared.items() if c.pp_cp)  # a declaration needs both axes
    wan = declared["wan"]
    assert wan.pp and wan.cp and not wan.pp_cp  # Wan has both, and still refuses PP x CP


def test_the_trainer_lets_cp_through_for_nucleus_and_refuses_it_for_wan():
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers import components, models
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    models.load_all()
    components.load_all()
    options.load({"primus_diffusion_parallel": {"sharding": "zero3"}})
    options.validate()
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)

    def args(model):
        return types.SimpleNamespace(
            model={"name": model},
            sections={
                "parallelism": {"pp_size": 2, "sp_size": 2},
                "training": {"gradient_accumulation_steps": 2},
            },
        )

    trainer._validate_pp(args("nucleus_moe"))
    with pytest.raises(ValueError, match="refused with context parallelism"):
        trainer._validate_pp(args("wan"))


def test_the_stage_entry_makes_the_refusals_predict_makes_under_cp():
    nm, ncw = _nucleus()
    from primus.backends.diffusion.diffusers.attention.cp import (
        ContextParallelUnsupported,
    )

    model = nm.PrimusNucleusMoEImageTransformer.load(
        {"arch": dict(ncw.ARCH), "seed": 0}, torch.float32, meta=True
    )
    plan = model.pp_plan()
    assert plan.check_inputs is nm.nucleus_pp_check_inputs
    latents = torch.zeros(ncw.BATCH, ncw.TOKENS, ncw.IN_CH)
    cond = {
        "encoder_hidden_states": torch.zeros(ncw.BATCH, ncw.TEXT, ncw.ARCH["joint_attention_dim"]),
        "img_shapes": [ncw.GRID] * ncw.BATCH,
    }
    plan.check_inputs(model, latents, None, cond)  # no CP applied: nothing to check
    model._parallel_config = types.SimpleNamespace(
        context_parallel_config=types.SimpleNamespace(ulysses_degree=2, ring_degree=1)
    )
    plan.check_inputs(model, latents, None, cond)  # divides
    with pytest.raises(ContextParallelUnsupported, match="takes no text mask"):
        plan.check_inputs(
            model, latents, None, dict(cond, encoder_hidden_states_mask=torch.ones(2, ncw.TEXT))
        )
    with pytest.raises(ContextParallelUnsupported, match=r"image_tokens=71"):
        plan.check_inputs(model, latents[:, :71], None, cond)
    odd = dict(cond, encoder_hidden_states=cond["encoder_hidden_states"][:, :5])
    with pytest.raises(ContextParallelUnsupported, match=r"text_tokens=5"):
        plan.check_inputs(model, latents, None, odd)
    assert issubclass(
        ContextParallelUnsupported, ValueError
    )  # what the engine defers and raises on every rank


@pytest.mark.parametrize("cp", [1, 2, 3])
def test_the_split_axes_rule_of_the_slice_runner_gives_nucleus_cp_carry_meta(cp):
    """The CP-local carry the slice runner derives from the full-sequence prologue output (image axis split, text whole, ``temb`` whole)
    is the one ``nucleus_cp_carry_meta`` states from the config (tiny video grid: 72 image tokens, 6 text tokens), so both ways of finding
    a receive buffer agree."""
    nm, ncw = _nucleus()
    model = nm.PrimusNucleusMoEImageTransformer.load({"arch": dict(ncw.ARCH), "seed": 0}, torch.float32)
    plan = model.pp_plan()
    batch = ncw._batch(0)
    latents, t, cond = batch["latents"], torch.rand(ncw.BATCH), batch["conditioning"]
    full = sr.carry_meta_from_prologue(
        model,
        plan.first_args(model, latents, t, cond),
        tuple(latents.shape),
        dict(plan.stage_kwargs(model, latents, t, cond)),
    )
    want = nm.nucleus_cp_carry_meta(model, cond["img_shapes"], ncw.TEXT, cp, torch.float32)
    assert sr.cp_local_signature(full, cp, (1, None, None)) == want
    assert want[1][0][1] == ncw.TEXT  # the text is carried at its full length
