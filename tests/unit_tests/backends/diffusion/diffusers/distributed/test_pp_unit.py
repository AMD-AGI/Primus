###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Pipeline parallelism, single process: the stage glue against the stock Wan forward, the stage
layout and trimming, the mesh arithmetic with a pipeline axis, and the refusals. The multi-process cases are
``test_pp_cpu.py``."""

import itertools

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers import WanTransformer3DModel  # noqa: E402

from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
    resolve_dims,
)
from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    PpConfig,
    split_blocks,
    trim_to_stage,
    validate_pp,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

# ---------------------------------------------------------------- the glue against the stock forward


def _tiny(layers=4, image=False, seed=0):
    torch.manual_seed(seed)
    cfg = dict(tm.WAN_CONFIG, num_layers=layers)
    if image:  # an I2V checkpoint: image_dim, and the added K/V projections of the cross attention
        cfg.update(image_dim=20, added_kv_proj_dim=cfg["num_attention_heads"] * cfg["attention_head_dim"])
    return tm.TinyWan(**cfg).eval()


def _inputs(image=False, seed=1):
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(2, 4, 2, 4, 4, generator=g)
    sigma = torch.rand(2, generator=g)
    text_len = 512 if image else 5  # stock diffusers splits the I2V context at shape[1] - 512
    cond = {"encoder_hidden_states": torch.randn(2, text_len, tm.WAN_CONFIG["text_dim"], generator=g)}
    if image:
        cond["encoder_hidden_states_image"] = torch.randn(2, 6, 20, generator=g)
    return latents, sigma, cond


def _stock(model, latents, sigma, cond):
    return WanTransformer3DModel.forward(
        model,
        hidden_states=latents,
        timestep=sigma * model.timestep_scale,
        encoder_hidden_states=cond["encoder_hidden_states"],
        encoder_hidden_states_image=cond.get("encoder_hidden_states_image"),
        return_dict=False,
    )[0]


def _composed(model, latents, sigma, cond, pp):
    plan = model.pp_plan()
    carry = plan.first_args(model, latents, sigma, cond)
    layout = split_blocks(len(model.blocks), pp)
    for k, ids in enumerate(layout):
        carry = plan.forward(
            model, [model.blocks[i] for i in ids], carry, tuple(latents.shape), k == 0, k == pp - 1
        )
        assert isinstance(carry, tuple) == (
            k < pp - 1
        )  # a non-last stage returns the 4-tuple, the last the prediction
    return carry


@pytest.mark.parametrize("image", [False, True], ids=["t2v", "i2v"])
@pytest.mark.parametrize("pp", [1, 2, 4])
def test_pp0_composed_stage_forwards_equal_the_stock_forward_bit_for_bit(pp, image):
    """The guard of the mirrored glue: any diffusers change to the Wan preamble / epilogue fails here."""
    model = _tiny(image=image)
    latents, sigma, cond = _inputs(image)
    with torch.no_grad():
        want = _stock(model, latents, sigma, cond)
        got = _composed(model, latents, sigma, cond, pp)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert torch.equal(got, want)


def test_pp0_the_glue_covers_the_primus_predict_path():
    model = _tiny()
    latents, sigma, cond = _inputs()
    with torch.no_grad():
        assert torch.equal(_composed(model, latents, sigma, cond, 2), model.predict(latents, sigma, cond))


def test_pp0_gradients_through_the_composed_stages_equal_the_stock_ones():
    model, ref = _tiny(), _tiny()
    latents, sigma, cond = _inputs()
    target = torch.randn(2, 4, 2, 4, 4)
    torch.nn.functional.mse_loss(_stock(ref, latents, sigma, cond), target).backward()
    torch.nn.functional.mse_loss(_composed(model, latents, sigma, cond, 4), target).backward()
    for (n, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
        assert p.grad is not None and torch.equal(p.grad, q.grad), n


def test_the_glue_refuses_a_per_token_timestep():
    model = _tiny()
    latents, _, cond = _inputs()
    plan = model.pp_plan()
    carry = plan.first_args(model, latents, torch.rand(2, 8), cond)  # [B, seq]: Wan 2.2 TI2V
    with pytest.raises(ValueError, match="TI2V"):
        plan.forward(model, list(model.blocks), carry, tuple(latents.shape), True, True)


# ---------------------------------------------------------------- stage layout and trimming


@pytest.mark.parametrize(
    "n,pp,expect",
    [
        (30, 2, [15, 15]),
        (30, 4, [7, 8, 8, 7]),  # the remainder goes to the middle stages
        (40, 4, [10, 10, 10, 10]),
        (40, 2, [20, 20]),
        (10, 4, [2, 3, 3, 2]),
        (31, 2, [16, 15]),
        (5, 2, [3, 2]),
        (4, 4, [1, 1, 1, 1]),
    ],
)
def test_split_blocks_is_contiguous_and_even_with_the_remainder_in_the_middle(n, pp, expect):
    layout = split_blocks(n, pp)
    assert [len(s) for s in layout] == expect
    assert list(itertools.chain(*layout)) == list(range(n))


def test_split_blocks_explicit_list_and_errors():
    assert [len(s) for s in split_blocks(10, 2, [3, 7])] == [3, 7]
    with pytest.raises(ValueError, match="summing to the block count"):
        split_blocks(10, 2, [3, 6])
    with pytest.raises(ValueError, match="pp_size"):
        split_blocks(10, 3, [5, 5])
    with pytest.raises(ValueError, match="fewer than pp_size"):
        split_blocks(3, 4)


@pytest.mark.parametrize("pp_rank", [0, 1, 2, 3])
def test_trim_keeps_the_full_model_names_and_the_stage_owns_only_its_parts(pp_rank):
    full = _tiny()
    names = set(full.state_dict())
    model = _tiny()
    trim_to_stage(model, pp_rank, 4)
    stage = set(model.state_dict())
    assert stage <= names  # the same FQNs as the full model
    assert [k for k in model.blocks] == [str(pp_rank)]  # an nn.ModuleDict keyed by the original block index
    first, last = pp_rank == 0, pp_rank == 3
    for prefix, owned in [("patch_embedding", first), ("condition_embedder", first), ("proj_out", last)]:
        assert any(n.startswith(prefix) for n in stage) == owned, prefix
    assert ("scale_shift_table" in stage) == (pp_rank == 3)
    assert hasattr(model, "rope")  # parameter-free: every stage keeps it
    assert model.pp_stage == (pp_rank, 4)
    # the union of the stages is the full model
    union = set()
    for k in range(4):
        m = _tiny()
        trim_to_stage(m, k, 4)
        union |= set(m.state_dict())
    assert union == names


def test_the_two_wan_methods_that_iterate_blocks_are_modules_on_a_stage():
    """On an nn.ModuleDict ``list(self.blocks)`` is the keys: fsdp_wrap_units() / ac_ffn_up_linears() must not be."""
    model = _tiny()
    trim_to_stage(model, 1, 2)
    units = model.fsdp_wrap_units()
    assert len(units) == 2 and all(isinstance(u, torch.nn.Module) for u in units)
    assert all(u is b for u, b in zip(units, model.blocks.values()))
    ups = model.ac_ffn_up_linears()
    assert len(ups) == 2 and all(isinstance(u, torch.nn.Linear) for u in ups)
    full = _tiny()
    assert all(isinstance(u, torch.nn.Module) for u in full.fsdp_wrap_units())  # ModuleList path unchanged
    assert len(full.ac_ffn_up_linears()) == 4


def test_a_stage_cannot_predict_on_its_own_and_reports_the_whole_model_flops():
    full = _tiny()
    latents, sigma, cond = _inputs()
    want = full.flops_per_sample(latents[:1], {k: v[:1] for k, v in cond.items()})
    model = _tiny()
    trim_to_stage(model, 1, 2)
    with pytest.raises(RuntimeError, match="pipeline stage 1 of 2"):
        model.predict(latents, sigma, cond)
    assert model.flops_per_sample(latents[:1], {k: v[:1] for k, v in cond.items()}) == want  # not half


def test_trim_rejects_a_model_without_a_plan_and_a_double_trim():
    class NoPlan(torch.nn.Module):
        pass

    with pytest.raises(ValueError, match="no pp_plan"):
        trim_to_stage(NoPlan(), 0, 2)
    model = _tiny()
    trim_to_stage(model, 0, 2)
    with pytest.raises(ValueError, match="already a pipeline stage"):
        trim_to_stage(model, 0, 2)
    with pytest.raises(ValueError, match="fewer than pp_size"):
        trim_to_stage(_tiny(layers=2), 0, 4)


class _TwoLists(torch.nn.Module):
    """A Flux-like model: two block lists that run one after the other, a prologue and an epilogue."""

    def __init__(self, n_joint=2, n_solo=3, dim=4):
        super().__init__()
        self.embed = torch.nn.Linear(dim, dim)
        self.joint = torch.nn.ModuleList([torch.nn.Linear(dim, dim) for _ in range(n_joint)])
        self.solo = torch.nn.ModuleList([torch.nn.Linear(dim, dim) for _ in range(n_solo)])
        self.head = torch.nn.Linear(dim, dim)

    def pp_plan(self):
        from primus.backends.diffusion.diffusers.interface import PpPlan

        def forward(model, blocks, carry, shape, first, last, scale=1.0):
            x = model.embed(carry[0]) if first else carry[0]
            for b in blocks:
                x = b(x) * scale
            return model.head(x) if last else (x,)

        return PpPlan(
            blocks=("joint", "solo"),
            prologue=("embed",),
            epilogue=("head",),
            forward=forward,
            first_args=lambda m, latents, t, c: (latents,),
            stage_kwargs=lambda m, latents, t, c: {"scale": 0.5},
        )


def test_a_plan_with_several_block_lists_is_cut_over_their_concatenation_and_keeps_every_name():
    names = set(_TwoLists().state_dict())
    union, seen = set(), []
    for k in range(2):
        m = _TwoLists()
        trim_to_stage(m, k, 2, [3, 2])  # global blocks 0..2 = joint 0, 1, solo 0; 3..4 = solo 1, 2
        assert m.pp_layout == [[0, 1, 2], [3, 4]]
        seen.append((list(m.joint), list(m.solo)))
        union |= set(m.state_dict())
    assert seen == [(["0", "1"], ["0"]), ([], ["1", "2"])]  # original index within each list
    assert union == names
    one = _TwoLists()
    trim_to_stage(one, 1, 2, [3, 2])
    out = one(torch.zeros(1, 4), shape=(1,), scale=0.5)  # stage_kwargs reach the stage forward as keywords
    assert out.shape == (1, 4)


def test_a_plan_naming_a_block_list_twice_or_not_a_module_list_is_refused():
    from primus.backends.diffusion.diffusers.distributed.pp import _block_lists

    class P:
        blocks = ("a", "a")

    with pytest.raises(ValueError, match="distinct"):
        _block_lists(P())
    m = _TwoLists()
    m.solo = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match="nn.ModuleList"):
        trim_to_stage(m, 0, 2)


# ---------------------------------------------------------------- mesh arithmetic with a pipeline axis


def test_pp_is_the_outermost_axis_and_pipeline_peers_share_a_sample_stream():
    """(pp, replicate, shard, cp, tp) = (2, 1, 2, 1, 1): rank = (pp_rank * 2 + shard)."""
    dims = ParallelDims(dp_replicate=1, dp_shard=2, pp=2)
    assert dims.world_size == 4 and dims.dp_size == 2 and dims.stage_size == 2
    assert [dims.pp_rank(r) for r in range(4)] == [0, 0, 1, 1]
    assert [dims.dp_rank(r) for r in range(4)] == [0, 1, 0, 1]  # the peers across stages share dp_rank
    assert [dims.coords(r) for r in range(4)] == [
        (0, 0, 0, 0),
        (0, 1, 0, 0),
    ] * 2  # coordinates within the stage
    assert len({dims.dp_rank(r) for r in range(4)}) == dims.dp_size


@pytest.mark.parametrize(
    "pp,rep,shard,cp,tp", [(2, 1, 2, 1, 1), (4, 1, 1, 1, 1), (2, 2, 1, 2, 1), (2, 1, 1, 2, 2)]
)
def test_pp_coordinates_cover_each_stage_once(pp, rep, shard, cp, tp):
    dims = resolve_dims(pp * rep * shard * cp * tp, dp_replicate=rep, cp=cp, tp=tp, pp=pp)
    assert (dims.pp, dims.dp_shard) == (pp, shard)
    per_stage = dims.stage_size
    for stage in range(pp):
        ranks = range(stage * per_stage, (stage + 1) * per_stage)
        assert {dims.pp_rank(r) for r in ranks} == {stage}
        assert {dims.coords(r) for r in ranks} == set(
            itertools.product(range(rep), range(shard), range(cp), range(tp))
        )
    assert len({dims.dp_rank(r) for r in range(dims.world_size)}) == dims.dp_size
    # the pipeline peers of a rank (same position in every stage) hold the same dp_rank
    for r in range(per_stage):
        assert len({dims.dp_rank(r + s * per_stage) for s in range(pp)}) == 1


def test_provider_writer_is_stage_zero_and_the_loss_holder_is_the_last_stage():
    dims = ParallelDims(dp_replicate=1, dp_shard=2, pp=2)
    assert [r for r in range(4) if dims.is_mp_src(r)] == [0, 1]  # one writer per dp rank, on stage 0
    assert [r for r in range(4) if dims.is_loss_holder(r)] == [2, 3]  # the loss is on the last stage
    plain = ParallelDims(dp_replicate=1, dp_shard=2)
    assert all(plain.is_mp_src(r) and plain.is_loss_holder(r) for r in range(2))  # pp = 1: the same rank
    both = ParallelDims(dp_replicate=1, dp_shard=1, cp=2, tp=2, pp=2)
    assert [r for r in range(8) if both.is_mp_src(r)] == [0]
    assert [r for r in range(8) if both.is_loss_holder(r)] == [4]


def test_pp_layout_errors():
    with pytest.raises(ValueError, match="not divisible"):
        resolve_dims(8, pp=3)
    with pytest.raises(ValueError, match="does not match"):
        resolve_dims(8, dp_replicate=2, cp=1, dp_shard=3, pp=2)
    with pytest.raises(ValueError, match=">= 1"):
        resolve_dims(8, pp=0)
    assert resolve_dims(8, pp=2).dp_shard == 4 and resolve_dims(8, pp=2, tp=2).dp_shard == 2
    with pytest.raises(ValueError, match="outside"):
        ParallelDims(dp_shard=2, pp=2).pp_rank(4)


# ---------------------------------------------------------------- refusals


def _validate(pp=2, **kw):
    base = dict(
        sharding="zero3", cp=1, tp=1, lora=False, quantized=False, grad_accum=2, objective="flow_matching"
    )
    base.update(kw)
    return validate_pp(pp, **base)


def test_pp_one_changes_nothing(fresh_options):
    _validate(pp=1, cp=2, tp=2, lora=True, quantized=True, sharding="ddp", grad_accum=1)
    _validate()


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
        (dict(grad_accum=1), "gradient_accumulation_steps >= pp_size"),
        (dict(data_source="online"), "data.source: online"),
    ],
)
def test_each_unsupported_pair_is_a_setup_error(fresh_options, kw, match):
    with pytest.raises(ValueError, match=match):
        _validate(**kw)


@pytest.mark.parametrize(
    "section,match",
    [
        ({"primus_diffusion_validation": {"every_n_steps": 10}}, "validation sampling"),
        ({"primus_diffusion_data": {"drop_last": False}}, "drop_last: false"),
        (
            {
                "primus_diffusion_parallel": {
                    "keep_self_attention_outputs": True,
                    "activation_checkpointing": True,
                }
            },
            "keep_self_attention_outputs: the selective-AC rule keeps each self-attention forward's output by op identity",
        ),
        (
            {"primus_diffusion_parallel": {"keep_ffn_up_outputs": True, "activation_checkpointing": True}},
            "keep_ffn_up_outputs: the selective-AC rule keeps the FFN up-projection's GEMM output",
        ),
    ],
)
def test_option_driven_refusals(fresh_options, section, match):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(section)
    with pytest.raises(ValueError, match=match) as refused:
        _validate()
    # each keep key gets its own reason: the attention keep is by op identity, not a GEMM rule, and neither names the
    # other key
    if "keep_self_attention_outputs" in match:
        assert "GEMM" not in str(refused.value) and "keep_ffn_up_outputs" not in str(refused.value)
    if "keep_ffn_up_outputs" in match:
        assert "self-attention" not in str(refused.value) and "keep_self_attention_outputs" not in str(
            refused.value
        )


def test_the_trainer_passes_the_data_source_to_the_pp_refusals(fresh_options):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_parallel={"sharding": "zero3"})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(
        sections={
            "parallelism": {"pp_size": 2},
            "training": {"gradient_accumulation_steps": 2},
            "data": {"source": "online"},
        }
    )
    with pytest.raises(ValueError, match="online"):
        trainer._validate_pp(args)


def test_a_data_index_with_more_than_one_latent_shape_is_refused_at_setup():
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.distributed.pp import check_single_shape

    check_single_shape(SimpleNamespace(index=SimpleNamespace(table=[(480, 832, 81)])))
    check_single_shape(object())  # a source without a shape table: the runtime agreement covers it
    with pytest.raises(ValueError, match="exactly one latent shape"):
        check_single_shape(SimpleNamespace(index=SimpleNamespace(table=[(480, 832, 81), (720, 1280, 81)])))


def test_the_gpipe_schedule_accepts_fewer_micro_batches_than_stages(fresh_options):
    from primus.backends.diffusion.diffusers import options

    options.load({"primus_diffusion_pp": {"schedule": "gpipe"}})
    _validate(grad_accum=1)
    options.load({"primus_diffusion_pp": {"schedule": "1f1b"}})
    with pytest.raises(ValueError, match="gpipe"):
        _validate(grad_accum=1)


def test_pp_options_are_validated(fresh_options):
    from primus.backends.diffusion.diffusers import options

    for bad, match in [
        ({"schedule": "interleaved"}, "schedule"),
        ({"stage_metadata": "lazy"}, "stage_metadata"),
        ({"split": [0, 4]}, ">= 1"),
        ({"split": ["a"]}, "block counts"),
    ]:
        options.load({"primus_diffusion_pp": bad})
        with pytest.raises(ValueError, match=match):
            PpConfig.from_options()
    options.load({"primus_diffusion_pp": {"split": [3, 1], "schedule": "gpipe", "stage_metadata": "dynamic"}})
    assert PpConfig.from_options() == PpConfig("gpipe", (3, 1), "dynamic")
    with pytest.raises(ValueError):  # a misspelled key fails like every primus_diffusion option
        options.load({"primus_diffusion_pp": {"schedul": "gpipe"}})
        options.validate()


def test_dynamic_stage_metadata_with_token_choice_needs_the_forward_context_api(fresh_options, monkeypatch):
    from torch.distributed import pipelining

    from primus.backends.diffusion.diffusers import options

    class WithApi:
        def register_forward_context(self, factory):
            """the registration the gates need"""

    class WithoutApi:
        pass

    tc = {"router": "token_choice"}
    options.load({"primus_diffusion_pp": {"stage_metadata": "dynamic"}, "primus_diffusion_moe": tc})
    monkeypatch.setattr(pipelining, "PipelineStage", WithoutApi)
    with pytest.raises(ValueError, match="needs torch's PipelineStage.register_forward_context"):
        _validate()
    monkeypatch.setattr(pipelining, "PipelineStage", WithApi)
    _validate()  # the gates can then skip torch's probe
    monkeypatch.setattr(pipelining, "PipelineStage", WithoutApi)
    options.load({"primus_diffusion_pp": {"stage_metadata": "static"}, "primus_diffusion_moe": tc})
    _validate()  # static metadata: the dry run is under no_grad
    options.load({"primus_diffusion_pp": {"stage_metadata": "dynamic"}})
    _validate()  # expert-choice routing counts nothing


# ---------------------------------------------------------------- trainer wiring, capability, policy pins


def _load(**sections):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(sections)
    options.validate()


def test_the_trainer_wires_the_pp_refusals(fresh_options):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_lora={"rank": 4})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(
        sections={"parallelism": {"pp_size": 2}, "training": {"gradient_accumulation_steps": 2}}
    )
    with pytest.raises(ValueError, match="LoRA"):
        trainer._validate_pp(args)


def test_the_trainer_reads_grad_accum_from_the_training_section(fresh_options):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_parallel={"sharding": "zero3"}, primus_diffusion_pp={"schedule": "1f1b"})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    ok = SimpleNamespace(
        sections={"parallelism": {"pp_size": 2}, "training": {"gradient_accumulation_steps": 2}}
    )
    trainer._validate_pp(ok)
    bad = SimpleNamespace(
        sections={"parallelism": {"pp_size": 2}, "training": {"gradient_accumulation_steps": 1}}
    )
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        trainer._validate_pp(bad)


def test_the_trainer_reads_the_installed_attention_backend_for_the_fp8_refusal(fresh_options, monkeypatch):
    """With the key unset the answer follows the shipped default only when Turbo can serve it: a fp8 default is
    refused with a usable Turbo and runs torch SDPA, which PP accepts, without one."""
    from types import SimpleNamespace

    from diffusers.models import attention_dispatch as ad

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    from primus.backends.diffusion.diffusers.attention import turbo
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(primus_diffusion_parallel={"sharding": "zero3"}, primus_diffusion_attention={})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(
        sections={"parallelism": {"pp_size": 2}, "training": {"gradient_accumulation_steps": 2}}
    )
    # a flash or fp8 default also asks for diffusers' flash_attn flag, which is False on an image without flash_attn
    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "fp8")
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)  # a usable Turbo
    with pytest.raises(ValueError, match="low-precision"):
        trainer._validate_pp(args)

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo here")

    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    trainer._validate_pp(args)


def test_only_wan_21_a14b_and_nucleus_declare_pp():
    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )
    from primus.backends.diffusion.diffusers.models.wan.a14b import (
        PrimusWan22A14BTransformer,
    )

    registry.validate_requests(tm.TinyWan, {"pp": 2})
    registry.validate_requests(PrimusWan22A14BTransformer, {"pp": 2})
    registry.validate_requests(
        PrimusNucleusMoEImageTransformer, {"pp": 2}
    )  # with ep: see test_nucleus_pp_unit
    registry.validate_requests(tm.TinyWan, {"pp": 1})
    with pytest.raises(registry.RegistryError, match="pp"):
        registry.validate_requests(PrimusFluxTransformer, {"pp": 2})
    with pytest.raises(registry.RegistryError, match="pp"):
        registry.validate_requests(tm.TinyQwenImage, {"pp": 2})


def test_policy_compiles_by_default_and_pins_fold_sync_free_and_reshard_under_pp(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    _load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_parallel={"sharding": "zero3"})
    res = pol.resolve(pol.Facts(fsdp=True, pp=2), {})
    # the default schedule is 1f1b: the compile default is on (the schedule table is in test_pp_compile_unit.py)
    assert res.items[pol.K_COMPILE].value is True and res.items[pol.K_COMPILE].source == "policy"
    assert res.items[pol.K_FOLD].value is False and "pp_size" in res.items[pol.K_FOLD].note
    assert res.items[pol.K_RESHARD].value is False and res.items[pol.K_RESHARD].source == "policy"
    assert res.items[pol.K_SYNC].value is False and "pp_size" in res.items[pol.K_SYNC].note
    flat = pol.resolve(pol.Facts(fsdp=True), {})
    assert pol.K_RESHARD not in flat.items  # pp=1 is untouched


def test_policy_refuses_an_explicit_fold_under_pp(fresh_options):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy as pol

    sec, key = pol.K_FOLD.split(".")
    options.load({sec: {key: True}})
    options.validate()
    with pytest.raises(ValueError, match="pp_size"):
        pol.resolve(pol.Facts(fsdp=True, pp=2), {})


def test_policy_keeps_an_explicit_reshard_after_forward_under_pp(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    sec, key = pol.K_RESHARD.split(".")
    _load(**{sec: {key: True, "sharding": "zero3"}})
    res = pol.resolve(pol.Facts(fsdp=True, pp=2), {})
    assert res.items[pol.K_RESHARD].value is True and res.items[pol.K_RESHARD].source == "explicit"


def test_policy_refuses_an_explicit_sync_free_under_pp(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    sec, key = pol.K_SYNC.split(".")
    _load(**{sec: {key: True}, "primus_diffusion_parallel": {"sharding": "zero3"}})
    with pytest.raises(ValueError, match="pp_size"):
        pol.resolve(pol.Facts(fsdp=True, pp=2), {})


# ---------------------------------------------------------------- the loss replay, the layout record, the FSDP root guard


def _engine_stub(**kw):
    """A ``PipelineEngine`` without a process group or a model: only what the loss closure and the layout check read."""
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

    eng = PipelineEngine.__new__(PipelineEngine)
    eng.loss_calls, eng._mb_metrics, eng._unscaled, eng._factor = 0, {}, {}, 1.0
    for k, v in kw.items():
        setattr(eng, k, v)
    return eng


def _replay_setup(objective_cls, factor=1.0):
    from primus.backends.diffusion.diffusers.distributed.pp import _Micro
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    obj = (objective_cls or FlowMatchingObjective)()
    x0, _, cond = tm.wan_batch(batch_size=1, seed=3)
    batch = {"latents": x0, "conditioning": cond}
    gen = torch.Generator().manual_seed(5)
    state = gen.get_state()
    xt, sigma, _ = obj.noise_batch(batch, gen)
    micro = _Micro(batch, state, xt, sigma, 1.0)
    eng = _engine_stub(_objective=obj, _generator=gen, _micros=[micro], _factor=factor)
    return eng, xt


def test_the_replayed_loss_accepts_exactly_one_predict_on_the_predrawn_xt():
    eng, xt = _replay_setup(None)
    out = torch.randn_like(xt, requires_grad=True)
    loss = eng._loss_closure(out, torch.tensor(0))
    assert torch.isfinite(loss) and eng._unscaled[0] == loss.detach()


def test_the_replayed_loss_refuses_a_second_predict_or_another_input():
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    class Twice(FlowMatchingObjective):
        def compute_loss(self, model, batch, *, generator=None):
            seen = []

            class Spy:
                def predict(self, latents, *args, **kw):
                    seen.append(latents)
                    return model.predict(latents, *args, **kw)

            res = super().compute_loss(Spy(), batch, generator=generator)
            model.predict(seen[0], None, None)  # a second forward on the same input
            return res

    class Shifted(FlowMatchingObjective):
        def noise_batch(
            self, batch, generator=None
        ):  # the replay sees another xt than the first stage was fed
            xt, sigma, target = super().noise_batch(batch, generator)
            return (xt + 1.0 if getattr(self, "shift", False) else xt), sigma, target

    eng, xt = _replay_setup(Twice)
    with pytest.raises(RuntimeError, match="2 times"):
        eng._loss_closure(torch.randn_like(xt), torch.tensor(0))
    eng, xt = _replay_setup(Shifted)
    eng._objective.shift = True  # the replay draws the same noise, then shifts it: not the pre-drawn xt
    with pytest.raises(RuntimeError, match="pre-drawn xt"):
        eng._loss_closure(torch.randn_like(xt), torch.tensor(0))


def test_the_reported_loss_is_not_scaled_by_the_gradient_factor():
    eng, xt = _replay_setup(None, factor=0.5)
    out = torch.randn_like(xt, requires_grad=True)
    scaled = eng._loss_closure(out, torch.tensor(0))
    assert torch.allclose(scaled, 0.5 * eng._unscaled[0]) and not scaled.equal(eng._unscaled[0])


def test_the_pp_layout_check_refuses_another_layout_and_a_checkpoint_without_one(tmp_path):
    base = {"pp": 2, "split": [[0, 1], [2, 3]], "schedule": "1f1b", "stage_size": 2}
    eng = _engine_stub()
    eng.pp_layout_record = lambda: dict(base)

    def write(layout):
        extra = {"providers": {}} if layout is None else {"providers": {}, "pp_layout": layout}
        torch.save({"extra": extra}, tmp_path / "trainer_state.pt")

    write(dict(base))
    eng._check_checkpoint_layout(str(tmp_path))  # the same layout is fine; the schedule may differ
    write(dict(base, schedule="gpipe"))
    eng._check_checkpoint_layout(str(tmp_path))
    for bad, key in [
        (dict(base, pp=4), "pp"),
        (dict(base, split=[[0], [1, 2, 3]]), "split"),
        (dict(base, stage_size=4), "stage_size"),
    ]:
        write(bad)
        with pytest.raises(ValueError, match="another pipeline layout") as exc:
            eng._check_checkpoint_layout(str(tmp_path))
        assert key in str(exc.value)
    write(None)
    with pytest.raises(ValueError, match="not written by a pipeline run"):
        eng._check_checkpoint_layout(str(tmp_path))


def test_the_fsdp_root_guard_names_the_problem():
    from primus.backends.diffusion.diffusers.distributed.pp import require_fsdp_root

    with pytest.raises(RuntimeError, match="not an FSDPModule"):
        require_fsdp_root(torch.nn.Linear(2, 2))


def test_wrap_units_must_be_modules():
    """A unit list of non-modules would be matched against ``model.modules()`` by identity and wrap nothing, silently."""
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.distributed.fsdp import _units

    model = SimpleNamespace(fsdp_wrap_units=lambda: ["transformer_blocks.0"])
    with pytest.raises(TypeError, match="must return nn.Module"):
        _units(model, "fsdp_wrap_units")
    ok = SimpleNamespace(fsdp_wrap_units=lambda: [torch.nn.Linear(1, 1)])
    assert len(_units(ok, "fsdp_wrap_units")) == 1
