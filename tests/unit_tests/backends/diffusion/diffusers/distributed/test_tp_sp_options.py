###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Opt-in sequence parallelism under TP (``parallelism.tp_sequence_parallel``): the key, its default and every refusal,
and the shape of the Wan plan (CPU, no process group). The numerics are in ``test_tp_sp_cpu.py``."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import (  # noqa: E402
    args,
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.distributed import tp  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
    resolve_dims,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    models.load_all()
    yield


def _load(**sections):
    options.load(sections)
    options.validate()


def _trainer():
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    return DiffusersTrainer.__new__(DiffusersTrainer)


def _args(model="wan", **parallelism):
    return SimpleNamespace(sections={"parallelism": parallelism}, model={"name": model})


# ------------------------------------------------------------------ the key
def test_the_key_is_a_public_parallelism_key_that_defaults_to_off():
    assert "tp_sequence_parallel" in args.PUBLIC_KEYS["parallelism"]
    assert not args._key_errors({"parallelism": {"tp_size": 2, "tp_sequence_parallel": True}})
    assert tp.tp_sequence_parallel({}) is False
    assert tp.tp_sequence_parallel({"tp_size": 2}) is False
    assert tp.tp_sequence_parallel({"tp_sequence_parallel": None}) is False
    assert tp.tp_sequence_parallel({"tp_sequence_parallel": False}) is False
    assert tp.tp_sequence_parallel({"tp_sequence_parallel": True}) is True
    assert ParallelDims().tp_sequence_parallel is False
    assert resolve_dims(4, tp=2).tp_sequence_parallel is False
    assert resolve_dims(4, tp=2, tp_sequence_parallel=True).tp_sequence_parallel is True
    assert resolve_dims(4, tp=2, tp_sequence_parallel=True).world_size == 4  # not a mesh axis


@pytest.mark.parametrize("value", ["true", "yes", 1, 2, 0])
def test_the_key_must_be_a_boolean(value):
    with pytest.raises(ValueError, match="true or false"):
        tp.tp_sequence_parallel({"tp_sequence_parallel": value})


def test_it_is_not_the_context_parallel_key():
    """``sp_size`` is the context-parallel degree on this path; a bare ``sequence_parallel`` is not accepted."""
    errors = args._key_errors({"parallelism": {"sequence_parallel": True}})
    assert errors and "tp_sequence_parallel" in errors[0]


# ------------------------------------------------------------------ refusals
def test_a_wan_run_with_tp_is_accepted():
    tp.validate_tp_sequence_parallel(2, 1, tm.TinyWan)
    tp.validate_tp_sequence_parallel(4, 1)


def test_tp_size_one_is_refused_not_ignored():
    with pytest.raises(ValueError, match=r"tp_size > 1 \(got 1\)"):
        tp.validate_tp_sequence_parallel(1, 1, tm.TinyWan)


@pytest.mark.parametrize("cp", [2, 4])
def test_context_parallelism_is_refused(cp):
    with pytest.raises(ValueError, match="context parallelism"):
        tp.validate_tp_sequence_parallel(2, cp, tm.TinyWan)


def test_a_model_without_a_sequence_plan_is_refused():
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from primus.backends.diffusion.diffusers.models.wan.a14b import (
        PrimusWan22A14BTransformer,
    )

    for cls in (tm.TinyQwenImage, PrimusFluxTransformer):
        assert not tp.supports_sequence_parallel(cls)
        with pytest.raises(ValueError, match="supported for Wan only"):
            tp.validate_tp_sequence_parallel(2, 1, cls)
    for cls in (tm.TinyWan, PrimusWan22A14BTransformer):  # both A14B experts are the Wan 2.1 architecture
        assert tp.supports_sequence_parallel(cls)


def test_apply_tp_refuses_a_model_without_a_plan_before_touching_it():
    qwen = tm.tiny_qwen_image()
    with pytest.raises(ValueError, match="no tp_sequence_plan"):
        tp.apply_tp(qwen, SimpleNamespace(size=lambda: 2), sequence_parallel=True)
    assert not any(hasattr(m, "_tp_partial_grad_params") for m in qwen.modules())


def _wan_styles(wan):
    """The styles ``apply_tp`` applies for ``sequence_parallel=True`` (the TP plan, then the sequence plan on top)."""
    plan = wan.tp_sequence_plan()
    return {**tp.check_plan(wan, 2, 1), **plan.styles}, plan.partial_grad_params


def test_the_wan_plan_covers_every_block_parameter():
    wan = tm.tiny_wan()
    styles, partial = _wan_styles(wan)
    tp._check_partial_grad_coverage(wan, styles, partial)  # the real plan raises nothing
    dropped = [p for p in partial if p != "blocks.0.scale_shift_table"]
    with pytest.raises(ValueError, match=r"blocks\.0\.scale_shift_table"):
        tp._check_partial_grad_coverage(wan, styles, dropped)


@pytest.mark.parametrize("variant", ["affine_norm3", "new_block_parameter"])
def test_apply_tp_refuses_a_block_parameter_the_plan_does_not_sum_before_touching_the_model(variant):
    """A model change that adds a parameter running on the sharded residual (an affine ``norm3``, a new per-block
    modulation parameter) would be averaged over ``tp``, silently scaling its gradient by 1 / tp: refused at setup.
    """
    wan = tm.tiny_wan()
    block = wan.blocks[1]
    dim = block.scale_shift_table.shape[-1]
    if variant == "affine_norm3":
        block.norm3 = torch.nn.LayerNorm(dim, elementwise_affine=True)
        name = "blocks.1.norm3.weight"
    else:
        block.extra_modulation = torch.nn.Parameter(torch.zeros(1, 1, dim))
        name = "blocks.1.extra_modulation"
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        tp.apply_tp(wan, SimpleNamespace(size=lambda: 2), sequence_parallel=True)
    assert not any(hasattr(m, "_tp_partial_grad_params") for m in wan.modules())


@pytest.mark.parametrize(
    "dims,match",
    [
        (ParallelDims(1, 2, 1, tp=1, tp_sequence_parallel=True), "tp_size > 1"),
        (ParallelDims(1, 1, 2, tp=2, tp_sequence_parallel=True), "context parallelism"),
    ],
)
def test_the_build_hook_refuses_what_the_trainer_refuses(monkeypatch, dims, match):
    """A hook run without the trainer (tests, scripts) refuses tp_size 1 and CP itself."""
    monkeypatch.setattr(tp, "get_parallel_mesh", lambda: SimpleNamespace(dims=dims, mesh="m", tp_mesh="t"))
    model = tm.tiny_wan()
    with pytest.raises(ValueError, match=match):
        tp.TpBuildHook().apply(model, None)


def test_the_trainer_wires_the_refusals():
    _load(primus_diffusion_parallel={"sharding": "zero3"})
    trainer = _trainer()
    trainer._validate_tp(_args(tp_size=2))  # off by default: a plain TP run
    trainer._validate_tp(_args(tp_size=2, tp_sequence_parallel=False))
    trainer._validate_tp(_args(tp_size=2, tp_sequence_parallel=True))  # Wan: accepted
    trainer._validate_tp(_args("wan2_2_a14b", tp_size=4, tp_sequence_parallel=True))
    trainer._validate_tp(_args(tp_size=1))  # tp_size 1 without the key: nothing to validate
    with pytest.raises(ValueError, match="tp_size > 1"):
        trainer._validate_tp(_args(tp_size=1, tp_sequence_parallel=True))
    with pytest.raises(ValueError, match="tp_size > 1"):
        trainer._validate_tp(_args(tp_sequence_parallel=True))
    with pytest.raises(ValueError, match="context parallelism"):
        trainer._validate_tp(_args(tp_size=2, sp_size=2, tp_sequence_parallel=True))
    for model in ("qwen_image", "flux"):
        with pytest.raises(ValueError, match="supported for Wan only"):
            trainer._validate_tp(_args(model, tp_size=2, tp_sequence_parallel=True))


@pytest.mark.parametrize(
    "sections,match",
    [
        ({"primus_diffusion_parallel": {"sharding": "ddp"}}, "DTensor"),
        ({"primus_diffusion_parallel": {"sharding": "zero1"}}, "DTensor"),
        ({"primus_diffusion_lora": {"rank": 4}}, "LoRA"),
        ({"primus_diffusion_precision": {"linear": "fp8"}}, "low-precision"),
        ({"primus_diffusion_validation": {"every_n_steps": 5}}, "validation sampling"),
        (
            {"primus_diffusion_parallel": {"activation_checkpointing": True, "keep_ffn_up_outputs": True}},
            "keep_ffn_up_outputs",
        ),
    ],
)
def test_every_tp_refusal_still_applies_with_sequence_parallelism(sections, match):
    _load(**sections)
    with pytest.raises(ValueError, match=match):
        _trainer()._validate_tp(_args(tp_size=2, tp_sequence_parallel=True))


def test_tp_x_cp_x_compile_is_refused_with_or_without_sequence_parallelism():
    _load(primus_diffusion_compile={"enable": True})
    for sp in (False, True):
        with pytest.raises(ValueError, match="context parallelism"):
            _trainer()._validate_tp(_args(tp_size=2, sp_size=2, tp_sequence_parallel=sp))
    _trainer()._validate_tp(_args(tp_size=2, tp_sequence_parallel=True))  # TP x SP x compile is allowed


# ------------------------------------------------------------------ the Wan plan
def test_the_wan_plan_replaces_the_row_parallel_styles_and_adds_the_gathers():
    from torch.distributed.tensor import Replicate, Shard
    from torch.distributed.tensor.parallel import PrepareModuleInput, RowwiseParallel

    from primus.backends.diffusion.diffusers.distributed.tp_sp import (
        ReplicatedCondition,
        ScatterTokens,
    )

    model = tm.tiny_wan()
    layers = model.config.num_layers
    plan = model.tp_sequence_plan()
    styles, base = plan.styles, model.tp_plan()
    assert isinstance(styles["patch_embedding"], ScatterTokens)
    assert isinstance(styles["condition_embedder"], ReplicatedCondition)
    head = styles["norm_out"]
    assert isinstance(head, PrepareModuleInput) and head.use_local_output
    assert head.input_layouts == (Shard(1),) and head.desired_input_layouts == (Replicate(),)
    for b in range(layers):
        for attn in ("attn1", "attn2"):
            gather = styles[
                f"blocks.{b}.{attn}"
            ]  # one gather of the hidden states; the text and RoPE pass through
            assert (
                isinstance(gather, PrepareModuleInput) and not gather.use_local_output
            )  # a DTensor feeds q/k/v
            assert gather.input_layouts == (Shard(1), None, None, None)
            assert gather.desired_input_layouts == (Replicate(), None, None, None)
        gather = styles[f"blocks.{b}.ffn"]
        assert gather.input_layouts == (Shard(1),) and gather.desired_input_layouts == (Replicate(),)
        for row in (f"blocks.{b}.attn1.to_out.0", f"blocks.{b}.attn2.to_out.0", f"blocks.{b}.ffn.net.2"):
            assert isinstance(styles[row], RowwiseParallel) and styles[row].output_layouts == (Shard(1),)
            assert isinstance(base[row], RowwiseParallel) and base[row].output_layouts == (Replicate(),)
    assert len(styles) == 3 + layers * 6
    # the styles that replace a tp_plan entry are exactly the row-parallel linears; the rest are new
    replaced = {n for n in styles if n in base}
    assert replaced == {n for n, s in base.items() if isinstance(s, RowwiseParallel)}
    assert set(plan.partial_grad_params) == {
        f"blocks.{b}.{leaf}"
        for b in range(layers)
        for leaf in ("scale_shift_table", "norm2.weight", "norm2.bias")
    }


def test_without_a_cross_attention_norm_only_the_modulation_table_is_partial():
    model = tm.TinyWan(**dict(tm.WAN_CONFIG, cross_attn_norm=False))
    assert sorted(model.tp_sequence_plan().partial_grad_params) == sorted(
        f"blocks.{b}.scale_shift_table" for b in range(tm.WAN_CONFIG["num_layers"])
    )


def test_the_default_model_has_no_sequence_plan():
    assert tm.tiny_qwen_image().tp_sequence_plan() is None
