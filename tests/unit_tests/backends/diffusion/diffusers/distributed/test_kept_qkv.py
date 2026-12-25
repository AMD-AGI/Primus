###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.keep_qkv_outputs``: selective AC keeping each Wan block's self-attention ``to_q`` /
``to_k`` / ``to_v`` outputs through ``primus_automodel::kept_linear`` (three per block), eager and under
``torch.compile`` (CPU). The toy model has ``ffn_dim`` != ``dim`` so the two kept_linear kinds differ in shape."""

import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.automodel.models.wan import (  # noqa: E402  (registers the op)
    kept_linear,
)
from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)

SEC = "primus_diffusion_parallel"
SKIP = "activation_checkpointing_skip_last_blocks"
DIM = 32  # num_attention_heads * attention_head_dim
CFG = dict(
    patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
    text_dim=16, freq_dim=16, ffn_dim=48, num_layers=3,
)  # fmt: skip
TOKENS = 8  # 2 x 4 x 4 latents with patch (1, 2, 2)
QKV = selective_ac.QKV_LINEARS_PER_BLOCK


def wan(layers=None, ffn_dim=None):
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    torch.manual_seed(0)
    cfg = dict(CFG)
    if layers:
        cfg["num_layers"] = layers
    if ffn_dim:
        cfg["ffn_dim"] = ffn_dim
    return PrimusWanTransformer(**cfg)


def step(model):
    torch.manual_seed(1)
    lat, txt = torch.randn(1, 4, 2, 4, 4), torch.randn(1, 5, 16)
    out = model(
        hidden_states=lat, timestep=torch.tensor([10.0]), encoder_hidden_states=txt, return_dict=False
    )[0]
    out.float().square().sum().backward()
    return [p.grad.clone() for p in model.parameters() if p.grad is not None]


@pytest.fixture
def load(fresh_options):
    def setter(compile_on=False, **parallel):
        sections = {SEC: {"activation_checkpointing": True, **parallel}}
        if compile_on:
            sections["primus_diffusion_compile"] = {"enable": True}
        options.load(sections)

    return setter


@pytest.fixture
def spy(monkeypatch):
    """``[(op name, weight shape)]`` of the first-forward MUST_SAVE decisions."""
    import torch.utils.checkpoint as ckpt

    kept = []
    real = ckpt.create_selective_checkpoint_contexts

    def wrapped(policy, *a, **k):
        def recording(ctx, func, *args, **kwargs):
            decision = policy(ctx, func, *args, **kwargs)
            if decision == ckpt.CheckpointPolicy.MUST_SAVE and not ctx.is_recompute:
                kept.append((str(func), tuple(args[1].shape) if len(args) > 1 else None))
            return decision

        return real(recording, *a, **k)

    monkeypatch.setattr(ckpt, "create_selective_checkpoint_contexts", wrapped)
    return kept


@pytest.fixture
def gemm_runs(monkeypatch):
    """Executions of kept_linear's forward GEMM, keyed by weight shape."""
    runs = {}
    real = kept_linear._linear

    def linear(x, weight, bias):
        runs[tuple(weight.shape)] = runs.get(tuple(weight.shape), 0) + 1
        return real(x, weight, bias)

    monkeypatch.setattr(kept_linear, "_linear", linear)
    return runs


def routed(model):
    return sorted(n for n, m in model.named_modules() if getattr(m, "_primus_ac_routed", False))


# ---- option ----------------------------------------------------------------------------------------------


def test_keep_qkv_is_declared_and_off_by_default(fresh_options):
    options.load({SEC: {"activation_checkpointing": True}})
    assert selective_ac.keep_qkv_option() is False
    assert selective_ac.keep_options() == (False, False)  # the two-value contract is unchanged
    options.load({SEC: {"activation_checkpointing": True, "keep_qkv_outputs": True}})
    options.validate()  # a declared key
    assert selective_ac.keep_qkv_option() is True


def test_keep_qkv_needs_activation_checkpointing(fresh_options):
    options.load({SEC: {"keep_qkv_outputs": True}})
    with pytest.raises(ValueError, match="activation_checkpointing"):
        selective_ac.keep_qkv_option()


def test_trainer_setup_refuses_keep_qkv_without_activation_checkpointing(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.distributed.test_kept_turbo_ops import (
        _trainer_args,
    )

    options.load({SEC: {"keep_qkv_outputs": True}})
    with pytest.raises(ValueError, match="activation_checkpointing"):
        DiffusersTrainer._validate_run_options(_trainer_args())


def test_trainer_setup_refuses_keep_qkv_with_context_parallelism(load):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.distributed.test_kept_turbo_ops import (
        _trainer_args,
    )

    load(keep_qkv_outputs=True)
    with pytest.raises(ValueError, match="keep_qkv_outputs is not supported with context parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=2))
    DiffusersTrainer._validate_run_options(_trainer_args(sp_size=1))  # sp_size 1 passes
    DiffusersTrainer._validate_run_options(_trainer_args())  # the default layout (no sp_size key) passes


@pytest.mark.parametrize("axis, name", [("tp_size", "tensor"), ("pp_size", "pipeline")])
@pytest.mark.parametrize("keep_qkv, fused", [(True, False), (False, True), (True, True)])
def test_trainer_setup_refuses_projection_keys_with_tensor_or_pipeline_parallelism(
    fresh_options, axis, name, keep_qkv, fused
):
    """Read by name, like sp_size: the tp_size / pp_size keys are declared by the TP / PP backends, not here."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.distributed.test_kept_turbo_ops import (
        _trainer_args,
    )

    sections = {SEC: {"activation_checkpointing": True, "keep_qkv_outputs": keep_qkv}}
    if fused:
        sections["primus_diffusion_wan"] = {"fused_qkv": True}
    options.load(sections)
    with pytest.raises(ValueError, match=f"not supported with {name} parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 2}))
    DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 1}))  # degree 1 passes
    DiffusersTrainer._validate_run_options(_trainer_args())  # the default layout (no key) passes
    with pytest.raises(ValueError, match="not supported with"):  # both axes at once
        DiffusersTrainer._validate_run_options(_trainer_args(tp_size=2, pp_size=2))


def test_trainer_setup_accepts_tensor_or_pipeline_parallelism_without_the_projection_keys(load):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.distributed.test_kept_turbo_ops import (
        _trainer_args,
    )

    load()  # AC on, both projection keys off
    DiffusersTrainer._validate_run_options(_trainer_args(tp_size=2))
    DiffusersTrainer._validate_run_options(_trainer_args(pp_size=2, tp_size=2))


def test_default_path_routes_and_keeps_nothing(load, spy):
    load()
    model = fsdp.apply_activation_checkpointing(wan())
    assert routed(model) == []
    step(model)
    assert spy == []


def test_other_keep_options_do_not_route_qkv(load, spy):
    load(keep_ffn_up_outputs=True)  # prepare() runs, but the qkv key is off
    model = fsdp.apply_activation_checkpointing(wan())
    assert all(n.endswith("ffn.net.0.proj") for n in routed(model))
    step(model)
    assert {s for _, s in spy} == {(CFG["ffn_dim"], DIM)}


# ---- routing and the policy keep exactly the intended outputs ---------------------------------------------


def test_only_self_attention_q_k_v_are_routed(load):
    load(keep_qkv_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    names = routed(model)
    assert len(names) == QKV * CFG["num_layers"]
    assert all(n.split(".")[-2:-1] == ["attn1"] or ".attn1." in n for n in names)
    assert {n.rsplit(".", 1)[-1] for n in names} == {
        "to_q",
        "to_k",
        "to_v",
    }  # not to_out, not cross-attention, not FFN


@pytest.mark.parametrize("compile_on", [False, True], ids=["eager", "compiled"])
def test_qkv_outputs_are_kept_not_recomputed_and_grads_are_unchanged(load, spy, gemm_runs, compile_on):
    n = CFG["num_layers"]
    load(compile_on=compile_on, keep_qkv_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    if compile_on:
        chook.apply_compile(model, CompileConfig(enable=True, backend="inductor", fullgraph=True))
    grads = step(model)
    assert spy == [("primus_automodel.kept_linear.default", (DIM, DIM))] * (
        QKV * n
    )  # exactly 3 per block, nothing else
    assert gemm_runs == {(DIM, DIM): QKV * n}, gemm_runs  # QKV per block per step, not 2x (no recompute)

    load(compile_on=compile_on)  # full AC, same compile mode: the reference gradients
    ref_model = fsdp.apply_activation_checkpointing(wan())
    if compile_on:
        chook.apply_compile(ref_model, CompileConfig(enable=True, backend="inductor", fullgraph=True))
    reference = step(ref_model)
    assert len(grads) == len(reference) > 10
    for g, r in zip(grads, reference):
        assert torch.equal(g, r)


def test_qkv_with_ffn_up_keeps_both_kinds_and_counts_them_per_kind(load, spy, gemm_runs, caplog):
    n = CFG["num_layers"]
    caplog.set_level(logging.INFO)
    load(keep_qkv_outputs=True, keep_ffn_up_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    step(model)
    shapes = sorted(s for _, s in spy)  # the first step's kept outputs
    step(model)  # the second forward reopens the first region: the report is emitted
    assert shapes == sorted([(DIM, DIM)] * (QKV * n) + [(CFG["ffn_dim"], DIM)] * n)
    assert (
        gemm_runs[(DIM, DIM)] == 2 * QKV * n and gemm_runs[(CFG["ffn_dim"], DIM)] == 2 * n
    )  # 2 steps, no recompute
    text = " ".join(r.getMessage() for r in caplog.records)
    assert (
        f"{n} FFN-up output(s) and 0 FFN-down output(s) and {QKV * n} qkv output(s) over {n} block(s)" in text
    )
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_attention_keep_and_qkv_keep_together_match_full_ac(load, spy, caplog):
    n = CFG["num_layers"]
    caplog.set_level(logging.INFO)
    load(keep_self_attention_outputs=True, keep_qkv_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    grads = step(model)
    attention = [k for k, _ in spy if "scaled_dot_product" in k]
    qkv = [k for k, _ in spy if "kept_linear" in k]
    assert len(attention) == n and len(qkv) == QKV * n and len(spy) == n + QKV * n, spy
    step(model)  # the second forward reopens the first region: the report is emitted
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    load()  # full AC: the reference gradients
    reference = step(fsdp.apply_activation_checkpointing(wan()))
    assert len(grads) == len(reference) > 10
    for g, r in zip(grads, reference):
        assert torch.equal(g, r)


def test_report_warns_when_qkv_kept_a_different_count(caplog):
    caplog.set_level(logging.INFO)
    ctx = selective_ac.make_context_fn(False, False, routed_qkv=True, linear_kinds={(DIM, DIM): "qkv"})
    ctx.blocks = 3
    ctx.kept["qkv"] = 3  # one per block would be the FFN-up rule; qkv must be three per block
    ctx._report_first_forward()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "expected 9 kept qkv output(s)" in warnings[0]


def test_kept_linear_without_kinds_still_counts_as_ffn_up():
    """A context built without ``linear_kinds`` (the FFN-up-only path) counts every kept_linear as FFN-up, as before."""
    ctx = selective_ac.make_context_fn(False, True, routed_ffn_up=True)
    assert ctx.linear_kinds == {} and ctx.routed_qkv is False


# ---- skip_last_blocks: only the checkpointed blocks are routed --------------------------------------------


def test_skipped_blocks_keep_the_stock_qkv_forward(load, spy):
    load(keep_qkv_outputs=True, **{SKIP: 2})
    model = fsdp.apply_activation_checkpointing(wan(layers=4))
    for i, block in enumerate(model.blocks):
        for lin in (block.attn1.to_q, block.attn1.to_k, block.attn1.to_v):
            assert getattr(lin, "_primus_ac_routed", False) is (i < 2), i
            assert ("forward" in vars(lin)) is (i < 2), i
    step(model)
    assert len(spy) == QKV * 2  # only the two checkpointed blocks keep


def test_skip_all_blocks_routes_nothing(load):
    load(keep_qkv_outputs=True, **{SKIP: 3})
    model = fsdp.apply_activation_checkpointing(wan())
    assert routed(model) == []


# ---- refusals ---------------------------------------------------------------------------------------------


def test_model_without_ac_qkv_linears_is_refused(load):
    load(keep_qkv_outputs=True)
    model = wan()
    model.ac_qkv_linears = None
    with pytest.raises(ValueError, match="has no ac_qkv_linears"):
        fsdp.apply_activation_checkpointing(model)


def test_unroutable_qkv_is_refused(load):
    class Lora(torch.nn.Linear):
        pass

    model = wan()
    old = model.blocks[1].attn1.to_k
    model.blocks[1].attn1.to_k = Lora(old.in_features, old.out_features)
    load(keep_qkv_outputs=True)
    with pytest.raises(ValueError, match="not a plain nn.Linear"):
        fsdp.apply_activation_checkpointing(model)


def test_dtensor_qkv_weights_are_refused(load, monkeypatch):
    monkeypatch.setattr(selective_ac, "_is_dtensor", lambda t: True)
    load(keep_qkv_outputs=True)
    with pytest.raises(ValueError, match="tensor parallelism"):
        fsdp.apply_activation_checkpointing(wan())


def test_qkv_and_ffn_up_with_the_same_weight_shape_are_refused(load):
    load(keep_qkv_outputs=True, keep_ffn_up_outputs=True)
    with pytest.raises(ValueError, match="same shape"):
        fsdp.apply_activation_checkpointing(wan(ffn_dim=DIM))


def test_qkv_alone_is_fine_when_ffn_up_has_the_same_shape(load, spy):
    load(keep_qkv_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan(ffn_dim=DIM))
    step(model)
    assert len(spy) == QKV * CFG["num_layers"]


def test_blocks_that_are_not_the_first_units_are_refused(load):
    load(keep_qkv_outputs=True)
    model = wan()
    real = model.ac_qkv_linears
    model.ac_qkv_linears = lambda: list(reversed(real()))  # wrong order for activation_checkpoint_units()
    with pytest.raises(ValueError, match="not the first checkpointed units"):
        fsdp.apply_activation_checkpointing(model)
