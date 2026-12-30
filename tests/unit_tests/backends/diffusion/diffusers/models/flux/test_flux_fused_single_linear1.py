###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.fused_linear1``: each single block's ``to_qkv`` and ``proj_mlp`` as ONE ``linear1`` parameter run by one Turbo
``linear_act_fp6``, CPU, tiny 256-aligned Flux, a fake Primus-Turbo (``fixtures/fake_fp6_turbo.py``: contract-level ``linear_act_fp6``
and the pending form of ``mlp_proj_fp6``, an exact ``gemm_fp6``) and the reference ``dit_qk_norm_rope`` of
``test_flux_fused_qk_norm_rope``.

Defended: the key is declared and off by default; every refusal (keys it needs, recipe, LoRA, parallelism axes) with its message; which blocks are bound, that ``linear1`` holds exactly the rows of ``to_qkv`` then
``proj_mlp`` (bitwise) and that ``proj_out`` stays whole; the export (``export_splits`` maps ``linear1`` back to the stock names, the
state dict round-trips bitwise) and the resume guard; that the bound model equals the unfused ``fused_single_mlp`` model in output and
every gradient; that the op gets the right operands (padded tokens, ONE weight, the MLP bias as the activation's, the q/k/v columns read
in place by the rope op with ITS bias, the ``main_grad`` arguments only when the flags are set); the per-call fallbacks (one ``linear1``
call, split); and the compositions with ``fused_single_act_pack``, ``fused_bias_colsum``, ``fused_ln_modulate_bwd``,
``joint_single_stream`` and ``fused_gated_residual``. The real kernels are checked on a GPU, not here.
"""

import logging
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
from torch._dynamo.backends.common import aot_autograd  # noqa: E402

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_linear1,
    fused_qkv,
    fused_single_mlp,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_fp6_turbo as fw,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (  # noqa: E402
    _trainer_args,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_ln_modulate_bwd import (  # noqa: E402
    OP,
    SPLIT_OP,
    install_rows_ops,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_qk_norm_rope import (  # noqa: E402
    RefOp,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402
    DIM,
    FLUX,
    MLP,
    MXFP6,
    PREC,
    SINGLE,
    flux,
    run,
    singles,
    stock_named,
)

KEY = fused_linear1.KEY
HOOKS = ("projection_fusion", "flux_fused_ops", "quantization", "flux_fused_mlp", "flux_fused_single_mlp")
BASE = {FLUX: {"fused_qkv": True, "fused_qk_norm_rope": True, "fused_single_mlp": True}}
ON = {FLUX: {**BASE[FLUX], "fused_linear1": True}}
ON_PACK = {FLUX: {**ON[FLUX], "fused_single_act_pack": True}}
ON_COLSUM = {FLUX: {**ON[FLUX], "fused_bias_colsum": True}}
QKV = 3 * DIM  # the tiny model's attention width is DIM: to_qkv is [3 * 256, 256]
N1 = QKV + MLP  # linear1 is [N1, DIM]


@pytest.fixture
def l1_fake(monkeypatch):
    """The fake Primus-Turbo of ``fake_fp6_turbo`` (exact ``gemm_fp6`` / ``mlp_fp6``, ``mlp_proj_fp6`` with the pending form,
    ``linear_act_fp6``, ``core.grad_ownership``) plus the reference ``dit_qk_norm_rope``; the per-call CUDA / BF16 guards are
    lifted. Returns ``(fake module, ops module, rope op)``."""
    module = fw.install(monkeypatch)
    ops = sys.modules["primus_turbo.pytorch.ops"]
    rope = RefOp()
    ops.dit_qk_norm_rope = rope
    fused_single_mlp.reset_calls()
    return module, ops, rope


def build(model, **sections):
    """The five build hooks the key touches, in order (what the trainer runs)."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    assert [h.name for h in hooks] == list(HOOKS)
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


def unfused(seed):
    """The same weights with ``fused_single_mlp`` and the q/k/v keys but not ``fused_linear1`` (the reference)."""
    options.reset_for_tests()
    return build(flux(seed=seed), **MXFP6, **BASE)


def stock_all(model, tensors):
    """``tensors`` (parameters or gradients by the model's own names) under the stock diffusers names: the halves of a split
    ``proj_out`` concatenated, the rows of a fused ``to_qkv`` or ``linear1`` split (``export_splits``)."""
    splits = model.export_splits() or {}
    out = {}
    for name, t in stock_named(model, tensors).items():
        pieces = splits.get(name)
        if pieces is None:
            out[name] = t
        else:
            out.update(dict(fused_qkv.split_rows(t, pieces)))
    return out


def assert_stock_close(model, got, ref_model, ref, rtol=1e-3, atol=1e-5):
    stock_m, stock_r = stock_all(model, got), stock_all(ref_model, ref)
    assert stock_m.keys() == stock_r.keys()
    for name, g in stock_m.items():
        torch.testing.assert_close(g, stock_r[name], rtol=rtol, atol=atol, msg=name)


# ---- registration, default off -----------------------------------------------------------------------------------------


def test_the_key_is_declared_default_off(fresh_options):
    models.load_all(strict=True)
    components.load_all()
    assert fused_linear1.option() is False
    options.load(ON)
    assert fused_linear1.option() is True
    options.validate()  # declared: no "unknown option" failure
    assert fused_linear1.KEY == "primus_diffusion_flux.fused_linear1"


def test_without_the_key_nothing_is_fused_and_proj_out_is_split(fresh_options, l1_fake):
    fake, _ops, _rope = l1_fake
    model = build(flux(seed=1), **MXFP6, **BASE)
    assert not any(fused_linear1.is_bound(b) for b in singles(model))
    assert all(hasattr(b, "proj_out_attn") and not hasattr(b, "proj_out") for b in singles(model))
    assert all(hasattr(b, "proj_mlp") and not hasattr(b, "linear1") for b in singles(model))
    assert not getattr(model, fused_linear1.MODEL_FLAG, False) and model._primus_split_proj_out
    run(model)
    assert fake.LINEAR_ACT_CALLS == [] and fake.PROJ_PENDING_CALLS == []
    assert "flux_fused_linear1" not in model.runtime_state()
    assert not any("linear1" in name for name in (model.export_splits() or {}))


# ---- what the key does -------------------------------------------------------------------------------------------------


def test_the_build_holds_the_rows_of_to_qkv_then_proj_mlp_as_one_parameter_in_proj_mlps_slot(
    fresh_options, l1_fake, monkeypatch
):
    ref = unfused(seed=2)
    options.reset_for_tests()
    messages = []
    monkeypatch.setattr(fused_single_mlp, "log", messages.append)
    model = build(flux(seed=2), **MXFP6, **ON)
    assert len(messages) == 1 and "fused_linear1" in messages[0] and f"{SINGLE} single blocks" in messages[0]
    for block, rblock in zip(singles(model), singles(ref)):
        assert fused_linear1.is_bound(block) and fused_single_mlp.is_bound(block)
        assert fused_linear1.sizes_of(block) == (QKV, MLP)
        assert type(block.linear1) is turbo.Float6Linear and type(block.proj_out) is turbo.Float6Linear
        assert not hasattr(block, "proj_mlp") and not hasattr(block.attn, "to_qkv")
        assert not hasattr(block, "proj_out_attn")  # proj_out is whole: no split
        assert block.linear1.weight.shape == (N1, DIM) and block.linear1.bias.shape == (N1,)
        assert block.proj_out.weight.shape == (DIM, DIM + MLP)
        # the rows are to_qkv's, then proj_mlp's, bit for bit (the build moves bytes); the class settings are proj_mlp's
        torch.testing.assert_close(block.linear1.weight[:QKV], rblock.attn.to_qkv.weight, rtol=0, atol=0)
        torch.testing.assert_close(block.linear1.weight[QKV:], rblock.proj_mlp.weight, rtol=0, atol=0)
        torch.testing.assert_close(block.linear1.bias[:QKV], rblock.attn.to_qkv.bias, rtol=0, atol=0)
        torch.testing.assert_close(block.linear1.bias[QKV:], rblock.proj_mlp.bias, rtol=0, atol=0)
        assert (
            block.linear1.config is rblock.proj_mlp.config or block.linear1.config == rblock.proj_mlp.config
        )
        assert block.linear1.min_tokens == rblock.proj_mlp.min_tokens and block.linear1.eval_bf16 is False
        # "same place": linear1 takes proj_mlp's slot of the block, ahead of proj_out and the attention
        names = list(block._modules)
        assert names.index("linear1") < names.index("proj_out") < names.index("attn")
    assert getattr(model, fused_linear1.MODEL_FLAG) and not getattr(model, "_primus_split_proj_out", False)
    assert model.export_merges() is None  # no stock tensor is the concatenation of live ones
    assert model.runtime_state()["flux_fused_linear1"] is True
    assert model.has_stock_layout_changes()


def test_the_export_maps_linear1_back_to_the_stock_names_and_the_state_round_trips_bitwise(
    fresh_options, l1_fake
):
    ref = unfused(seed=3)
    ref_state = {k: v.clone() for k, v in ref.stock_state_dict(dict(ref.state_dict())).items()}
    options.reset_for_tests()
    model = build(flux(seed=3), **MXFP6, **ON)
    splits = model.export_splits()
    for i in range(SINGLE):
        base = f"single_transformer_blocks.{i}"
        for kind in ("weight", "bias"):
            pieces = splits[f"{base}.linear1.{kind}"]
            assert pieces == [
                (f"{base}.attn.to_q.{kind}", 0, DIM),
                (f"{base}.attn.to_k.{kind}", DIM, DIM),
                (f"{base}.attn.to_v.{kind}", 2 * DIM, DIM),
                (f"{base}.proj_mlp.{kind}", QKV, MLP),
            ]
        assert f"{base}.attn.to_qkv.weight" not in splits  # the folded projection has no entry of its own
    assert (
        "transformer_blocks.0.attn.to_qkv.weight" in splits
    )  # the double blocks' fused projections still do
    state = model.state_dict()
    assert "single_transformer_blocks.0.linear1.weight" in state
    assert not any(".proj_mlp." in k or "single_transformer_blocks.0.attn.to_qkv" in k for k in state)
    stock = model.stock_state_dict(dict(state))
    assert stock.keys() == ref_state.keys()
    assert (
        "single_transformer_blocks.0.proj_mlp.weight" in stock
        and "single_transformer_blocks.1.attn.to_k.bias" in stock
    )
    for name, value in stock.items():
        torch.testing.assert_close(value, ref_state[name], rtol=0, atol=0, msg=name)


def test_the_bound_model_equals_the_unfused_one_in_output_and_every_gradient(fresh_options, l1_fake):
    fake, _ops, _rope = l1_fake
    ref = unfused(seed=4)
    out_r, grads_r = run(ref)
    fake.reset()
    options.reset_for_tests()
    model = build(flux(seed=4), **MXFP6, **ON)
    out_m, grads_m = run(model)
    torch.testing.assert_close(out_m, out_r, rtol=1e-4, atol=1e-5)
    assert_stock_close(model, grads_m, ref, grads_r)
    for i in range(
        SINGLE
    ):  # linear1's rows and bias all receive a gradient (zero-init hides it in other models)
        g = grads_m[f"single_transformer_blocks.{i}.linear1.weight"]
        assert g.shape == (N1, DIM) and g[:QKV].abs().sum() > 0 and g[QKV:].abs().sum() > 0, i
        bias_g = grads_m[f"single_transformer_blocks.{i}.linear1.bias"]
        assert (
            bias_g[:QKV].abs().sum() > 0 and bias_g[QKV:].abs().sum() > 0
        ), i  # the rope op's and the activation's
        assert grads_m[f"single_transformer_blocks.{i}.proj_out.weight"].abs().sum() > 0
    assert grads_m["single_transformer_blocks.0.proj_out.weight"].shape == (DIM, DIM + MLP)


def test_the_ops_get_padded_tokens_one_weight_in_place_and_the_activation_pending(fresh_options, l1_fake):
    fake, _ops, rope = l1_fake
    model = build(flux(seed=5), **MXFP6, **ON)
    run(model)
    block = model.single_transformer_blocks[0]
    assert (
        len(fake.LINEAR_ACT_CALLS) == len(fake.PROJ_PENDING_CALLS) == fused_single_mlp.call_count() == SINGLE
    )
    first = fake.LINEAR_ACT_CALLS[0]
    assert first["x"] == (256, DIM) and first["act_features"] == MLP  # 2 x 22 tokens padded to the tile
    assert first["weight"] == (N1, DIM)  # ONE weight, no concatenation made per call
    assert first["w_ptr"] == block.linear1.weight.data_ptr()
    assert first["bias"] == (MLP,)  # the MLP's bias is the activation's; the qkv bias is the rope op's
    assert (
        first["config"] is block.linear1.config and first["wgrad_overwrite"] is None and first["fuse"] is None
    )
    proj = fake.PROJ_PENDING_CALLS[0]
    assert proj["x"] == (256, MLP) and proj["o"] == (256, DIM) and proj["w_o"] == (DIM, DIM + MLP)
    assert proj["w_o_ptr"] == block.proj_out.weight.data_ptr() and proj["b_out"] is None
    assert proj["config"] is block.linear1.config and proj["merged_act_pack"] is False
    # the rope op read the q/k/v columns in place: a view with a row stride of the whole width, and linear1's qkv bias
    single_calls = [c for c in rope.calls if c["txt_qkv"] is None]
    assert len(single_calls) == SINGLE
    qkv = single_calls[0]["qkv"]
    assert qkv.shape == (2, 22, QKV) and qkv.stride() == (22 * N1, N1, 1)
    bias = single_calls[0]["bias"]
    assert bias is not None and bias.shape == (QKV,)
    torch.testing.assert_close(bias, block.linear1.bias[:QKV].detach(), rtol=0, atol=0)


def test_the_single_blocks_have_no_gemm_of_their_own_widths_left(fresh_options, l1_fake):
    """Identity of the call: the only ``gemm_fp6`` calls the key removes are the single blocks' ``to_qkv`` ones (the double blocks'
    two projections per block keep theirs); the first-linear op is called once per single block."""
    fake, ops, _rope = l1_fake
    inner = ops.gemm_fp6

    def counted(seen):
        def spy(a, b, *args, **kwargs):
            seen.append(tuple(b.shape))
            return inner(a, b, *args, **kwargs)

        return spy

    before, after = [], []
    ops.gemm_fp6 = counted(before)
    run(unfused(seed=6))
    options.reset_for_tests()
    ops.gemm_fp6 = counted(after)
    run(build(flux(seed=6), **MXFP6, **ON))
    assert before.count((QKV, DIM)) - after.count((QKV, DIM)) == SINGLE
    assert len(before) - len(after) == SINGLE  # nothing else changed in the stock GEMM calls
    assert len(fake.LINEAR_ACT_CALLS) == SINGLE


def test_a_call_the_op_does_not_take_is_one_linear1_call_split_and_equals_the_unfused_model(
    fresh_options, l1_fake, monkeypatch
):
    fake, _ops, rope = l1_fake
    ref = unfused(seed=7)
    out_r, grads_r = run(ref)
    fake.reset()
    rope.calls.clear()  # the unfused reference's calls (to_qkv's bias) are not the fused model's
    options.reset_for_tests()
    model = build(flux(seed=7), **MXFP6, **ON)
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: False)
    out_m, grads_m = run(model)
    assert fake.LINEAR_ACT_CALLS == [] and fake.PROJ_PENDING_CALLS == []
    # the rope op got the q/k/v columns of the one linear1 call, bias included (it adds none itself)
    single_calls = [c for c in rope.calls if c["txt_qkv"] is None]
    assert len(single_calls) == SINGLE and all(c["bias"] is None for c in single_calls)
    torch.testing.assert_close(out_m, out_r, rtol=1e-4, atol=1e-5)
    assert_stock_close(model, grads_m, ref, grads_r)


@pytest.mark.parametrize("why", ["not_bf16_cuda", "few_tokens", "eval_bf16", "fp8_switch"])
def test_a_call_the_op_does_not_take_says_which_condition_and_carries_the_activation(
    fresh_options, l1_fake, monkeypatch, why
):
    _fake, ops, _rope = l1_fake
    block = singles(build(flux(seed=8), **MXFP6, **ON))[0]
    x = torch.randn(2, 22, DIM)
    if why == "not_bf16_cuda":
        monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: False)
    elif why == "few_tokens":
        block.linear1.min_tokens = 10**6
    elif (
        why == "fp8_switch"
    ):  # the schedule's flip at fprop_switch_step: linear1 runs its own FP8 forward, still one call
        calls = []

        def fp8_linear(x, linear, add_bias=True):
            calls.append(linear)
            return torch.nn.functional.linear(x, linear.weight, linear.bias if add_bias else None)

        monkeypatch.setattr(turbo, "_fp8_switch_linear", fp8_linear)
        block.linear1.fprop_override = "fp8"
    else:
        block.linear1.eval_bf16, block.training = True, False
    first = fused_single_mlp._linear1_first(block, ops, x, False)
    assert first.pending is None and first.qkv_bias is None and first.real == 44
    assert first.qkv.shape == (2, 22, QKV) and first.act.shape == (2, 22, MLP)
    with torch.no_grad():
        y = block.linear1(x)
        torch.testing.assert_close(first.qkv, y[..., :QKV], rtol=0, atol=0)
        torch.testing.assert_close(first.act, torch.nn.functional.gelu(y[..., QKV:], approximate="tanh"))
    assert fused_single_mlp._linear1_proj_out(block, ops, first, torch.randn(2, 22, DIM)) is None
    if why == "fp8_switch":
        assert calls == [block.linear1] * 2  # the fallback's call and the control call: each one linear1 call


def test_the_act_pack_key_reaches_the_consumer_and_the_colsum_key_the_producer(fresh_options, l1_fake):
    fake, _ops, _rope = l1_fake
    run(build(flux(seed=9), **MXFP6, **ON_PACK))
    assert fake.PROJ_PENDING_CALLS and all(c["merged_act_pack"] is True for c in fake.PROJ_PENDING_CALLS)

    fake.reset()
    options.reset_for_tests()
    run(build(flux(seed=9), **MXFP6, **ON_COLSUM))
    assert fake.LINEAR_ACT_CALLS and all(c["triton_colsum"] is True for c in fake.LINEAR_ACT_CALLS)
    assert all(
        c["triton_colsum"] is False for c in fake.PROJ_PENDING_CALLS
    )  # fc1's bias gradient is the producer's


# ---- main_grad arguments (flat_fused_wgrad) -----------------------------------------------------------------------------------------


def test_the_wgrad_arguments_of_the_two_call_sites_are_none_without_the_flag_and_flags_per_tensor_with_it():
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.quantization import wgrad_args

    def mod(bias=True, fused=True):
        m = SimpleNamespace(bias=object() if bias else None)
        setattr(m, wgrad_args.FUSED_WGRAD_FLAG, fused)
        return m

    assert wgrad_args.linear_act_wgrad_kwargs(mod()) == {
        "fuse_bgrad_accum_pattern": "megatron",
        "wgrad_overwrite": (True, False),
        "bgrad_into_main_grad": False,
    }
    assert wgrad_args.linear_act_wgrad_kwargs(mod(bias=False))["wgrad_overwrite"] == (True,)
    assert (
        wgrad_args.linear_act_wgrad_kwargs(mod(fused=False)) == {}
    )  # a recipe with no main_grad path passes none
    assert wgrad_args.mlp_proj_pending_wgrad_kwargs(mod()) == {
        "fuse_bgrad_accum_pattern": "megatron",
        "wgrad_overwrite": (False, False, True, False),
        "bgrad_into_main_grad": False,
    }
    assert wgrad_args.mlp_proj_pending_wgrad_kwargs(mod(fused=False)) == {}


def test_with_flat_fused_wgrad_the_weight_gradients_go_to_main_grad_and_the_arguments_are_one_weight_then_the_bias(
    fresh_options, l1_fake
):
    """The flags the call sites pass: ``(True, False)`` for ``linear1``'s weight and its bias (the bias gradient comes back as
    usual), ``(w1, b1, w_o, w_2) = (False, False, True, False)`` for the whole ``proj_out``; the ``linear1`` weight gradient lands in
    its ``main_grad`` as ONE ``[N, K]`` buffer and equals the unfused model's two weight gradients stacked."""
    from primus.backends.diffusion.diffusers.quantization import wgrad_args

    fake, _ops, _rope = l1_fake
    ref = unfused(seed=10)
    _, grads_r = run(ref)
    fake.reset()
    options.reset_for_tests()
    model = build(flux(seed=10), **MXFP6, **ON)
    fused = []
    for block in singles(model):
        for linear in (block.linear1, block.proj_out):
            weight = linear.weight
            weight.main_grad = torch.zeros(weight.shape, dtype=torch.bfloat16)
            weight.grad_added_to_main_grad = True
            setattr(linear, wgrad_args.FUSED_WGRAD_FLAG, True)
            fused.append(weight)
    run(model)
    first = fake.LINEAR_ACT_CALLS[0]
    assert first["fuse"] == "megatron" and first["wgrad_overwrite"] == (True, False)
    assert first["bgrad_into_main_grad"] is False
    proj = fake.PROJ_PENDING_CALLS[0]
    assert proj["fuse"] == "megatron" and proj["wgrad_overwrite"] == (False, False, True, False)
    for i, block in enumerate(singles(model)):
        want = torch.cat([grads_r[f"single_transformer_blocks.{i}.attn.to_qkv.weight"],
                          grads_r[f"single_transformer_blocks.{i}.proj_mlp.weight"]], 0)  # fmt: skip
        torch.testing.assert_close(block.linear1.weight.main_grad.float(), want, rtol=2e-2, atol=1e-3)
        assert (
            block.linear1.weight.grad is not None
        )  # the placeholder autograd was handed; the gradient is in main_grad
        assert block.linear1.bias.grad is not None  # the bias gradient is returned as usual


# ---- refusals ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["fused_single_mlp", "fused_qkv", "fused_qk_norm_rope"])
def test_a_missing_required_key_is_refused_naming_it(fresh_options, missing):
    flux_keys = {**ON[FLUX], missing: False}
    options.load({**MXFP6, FLUX: flux_keys})
    with pytest.raises(ValueError, match=rf"{KEY} needs {FLUX}\.{missing} .*also turn on {FLUX}\.{missing}"):
        fused_linear1.check_options()


def test_the_precision_must_be_mxfp6(fresh_options):
    options.load(ON)  # no primus_diffusion_precision section: bf16
    with pytest.raises(ValueError, match=rf"{KEY} needs {PREC}\.linear: mxfp6 \(got bf16\)"):
        fused_linear1.check_options()
    options.reset_for_tests()
    options.load({**MXFP6, **ON})
    fused_linear1.check_options()  # the complete set passes, with no gather and with either recipe: the config is the precision's
    options.reset_for_tests()
    options.load({PREC: {**MXFP6[PREC], "mxfp6_prequant_gather": True}, **ON})
    fused_linear1.check_options()


@pytest.mark.parametrize("backend", [None, "default", "flydsl", "aiter"])
def test_the_backend_must_be_flydsl_hybrid(fresh_options, backend):
    """``mxfp6_backend`` other than ``flydsl_hybrid`` (the default included) is refused, naming the key and the value, as
    ``fused_single_act_pack`` refuses it; a trainer setup refuses it too."""
    precision = {k: v for k, v in MXFP6[PREC].items() if k != "mxfp6_backend"}
    if backend is not None:
        precision["mxfp6_backend"] = backend
    options.load({PREC: precision, **ON})
    with pytest.raises(
        ValueError, match=rf"{KEY} needs {PREC}\.mxfp6_backend: flydsl_hybrid \(got {backend or 'default'}\)"
    ):
        fused_linear1.check_options()
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    with pytest.raises(ValueError, match=f"{KEY} needs {PREC}.mxfp6_backend: flydsl_hybrid"):
        DiffusersTrainer._validate_run_options(_trainer_args())


def _until_single(model):
    """The hooks before the single-block one (options already loaded)."""
    models.load_all(strict=True)
    components.load_all()
    for h in sorted(
        (h for h in extension_points.model_build_hooks if h.name in HOOKS[:-1]), key=lambda h: h.order
    ):
        if h.applies(model, None):
            h.apply(model, None)
    return model


def test_a_block_with_mixed_configs_or_a_to_qkv_that_is_not_an_mxfp6_linear_is_refused(
    fresh_options, l1_fake
):
    from tests.unit_tests.backends.diffusion.diffusers.quantization import (
        test_mxfp6_precision as mx,
    )

    options.load({**MXFP6, **ON})
    model = _until_single(flux(seed=11))
    block = model.single_transformer_blocks[0]
    fused_linear1.check_block(
        "single_transformer_blocks[0]", block
    )  # the unbuilt block of a good model passes
    qkv = block.attn.to_qkv
    other = types.SimpleNamespace(**vars(block.proj_mlp.config), fprop_weight_format=mx.Format.E2M1_X2)
    qkv.config = other
    with pytest.raises(ValueError, match="different MXFP6 configs"):
        fused_linear1.check_block("single_transformer_blocks[0]", block)
    qkv.config = block.proj_mlp.config
    block.attn.to_qkv = torch.nn.Linear(DIM, QKV)
    with pytest.raises(ValueError, match="to_qkv is Linear, not an MXFP6 linear"):
        fused_linear1.check_block("blk", block)
    block.attn.to_qkv = qkv
    qkv.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="to_qkv is frozen"):
        fused_linear1.check_block("blk", block)
    qkv.weight.requires_grad_(True)
    qkv.bias = None
    with pytest.raises(ValueError, match="differ in having a bias"):
        fused_linear1.check_block("blk", block)


def test_lora_is_refused_by_the_hook_and_by_trainer_setup(fresh_options, l1_fake):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({**MXFP6, **ON})
    model = _until_single(flux(seed=12))
    options.reset_for_tests()
    options.load({**MXFP6, **ON, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match=f"{KEY} is not supported with LoRA"):
        fused_single_mlp.FusedSingleMlpBuildHook().apply(model, None)
    options.reset_for_tests()
    options.load({FLUX: {"fused_linear1": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match=f"{KEY} is not supported with LoRA"):
        DiffusersTrainer._validate_run_options(_trainer_args())


def test_trainer_setup_refuses_context_tensor_pipeline_parallelism_and_checks_the_key_set(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({FLUX: {"fused_linear1": True}})  # alone, so that this key's own refusal is the one raised
    with pytest.raises(ValueError, match=f"{KEY} is not supported with context parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=2))
    for axis, name in (("tp_size", "tensor"), ("pp_size", "pipeline")):
        with pytest.raises(ValueError, match=f"{KEY} is not supported with {name} parallelism"):
            DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 2}))
    options.reset_for_tests()
    options.load({**MXFP6, **ON})
    DiffusersTrainer._validate_run_options(_trainer_args())  # the complete key set passes the default layout
    options.reset_for_tests()
    options.load({FLUX: {"fused_linear1": True}})  # nothing it needs
    with pytest.raises(ValueError, match=f"{KEY} needs {FLUX}.fused_single_mlp"):
        DiffusersTrainer._validate_run_options(_trainer_args())


def test_the_build_hook_alone_with_the_key_is_an_error_not_a_silent_no_op(fresh_options):
    options.load({**MXFP6, FLUX: {"fused_linear1": True}})
    assert fused_single_mlp.FusedSingleMlpBuildHook().applies(None, None) is True
    with pytest.raises(ValueError, match=f"{KEY} needs {FLUX}.fused_single_mlp"):
        fused_single_mlp.FusedSingleMlpBuildHook().apply(None, None)


# ---- resume guard --------------------------------------------------------------------------------------------------------


def test_resume_across_the_key_is_refused_both_ways_and_names_it(fresh_options, l1_fake):
    on = build(flux(seed=13), **MXFP6, **ON)
    saved_on = dict(on.runtime_state())
    options.reset_for_tests()
    off = build(flux(seed=13), **MXFP6, **BASE)
    saved_off = dict(off.runtime_state())
    assert "flux_fused_linear1" in saved_on and "flux_fused_linear1" not in saved_off
    on.check_resume_state(saved_on)
    off.check_resume_state(saved_off)
    with pytest.raises(ValueError, match="fused_linear1=false, this run has true") as err:
        on.check_resume_state(saved_off)
    assert "parameter names" in str(err.value)
    with pytest.raises(ValueError, match="fused_linear1=true, this run has false"):
        off.check_resume_state(saved_on)


# ---- compositions ------------------------------------------------------------------------------------------------------

LN_HOOKS = HOOKS  # flux_fused_ops binds the double blocks' norms and the q/k norm and RoPE processors
ON_LN = {FLUX: {**ON[FLUX], "fused_ln_modulate_bwd": True}}
BASE_LN = {FLUX: {**BASE[FLUX], "fused_ln_modulate_bwd": True}}
DUAL = 2  # double blocks of the tiny model


@pytest.fixture
def ln_stack(monkeypatch, l1_fake):
    """``l1_fake`` plus the fake ``adaln_modulate_bsh_rows_alias`` / ``adaln_modulate_bsh_rows_split`` of ``fused_ln_modulate_bwd``'s
    tests. Returns ``(fake, ops, rope, calls)``.
    """
    from collections import Counter

    fake, ops, rope = l1_fake
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    calls = Counter()
    install_rows_ops(monkeypatch, calls)
    return fake, ops, rope, calls


def test_fused_ln_modulate_bwd_gives_the_single_block_one_alias(fresh_options, ln_stack):
    """One consumer of the modulated stream: no ``adaln_modulate_bsh_rows_split`` for the single blocks (the double blocks' norms
    are the alias op's anyway); the model equals the unfused one."""
    fake, _ops, _rope, calls = ln_stack
    ref = build(flux(seed=12), **MXFP6, **BASE_LN)
    out_r, grads_r = run(ref)
    assert calls[SPLIT_OP] == SINGLE  # without linear1 the single blocks take the two-alias split
    calls.clear()
    options.reset_for_tests()
    model = build(flux(seed=12), **MXFP6, **ON_LN)
    out_m, grads_m = run(model)
    assert calls[SPLIT_OP] == 0
    assert calls[OP] == 4 * DUAL + SINGLE  # the double blocks' four norms each, one per single block
    assert len(fake.LINEAR_ACT_CALLS) == SINGLE
    torch.testing.assert_close(out_m, out_r, rtol=1e-4, atol=1e-5)
    assert_stock_close(model, grads_m, ref, grads_r)


JOINT_HOOKS = HOOKS + ("flux_joint_single_stream",)


def test_joint_single_stream_composes_with_the_fused_first_linear(fresh_options, l1_fake):
    """``joint_single_stream`` (a mode of the same bound forward: ``encoder_hidden_states=None``) with the key on equals the same stream
    without it, and every single block still ran the producer / consumer pair."""
    fake, _ops, _rope = l1_fake
    joint = {FLUX: {**BASE[FLUX], "joint_single_stream": True}}
    joint_on = {FLUX: {**joint[FLUX], "fused_linear1": True}}

    def build_joint(model, **sections):
        options.load(sections)
        models.load_all(strict=True)
        components.load_all()
        for h in sorted(
            (h for h in extension_points.model_build_hooks if h.name in JOINT_HOOKS), key=lambda h: h.order
        ):
            if h.applies(model, None):
                h.apply(model, None)
        return model

    ref = build_joint(flux(seed=13), **MXFP6, **joint)
    out_r, grads_r = run(ref)
    fake.reset()
    options.reset_for_tests()
    model = build_joint(flux(seed=13), **MXFP6, **joint_on)
    out_m, grads_m = run(model)
    assert len(fake.LINEAR_ACT_CALLS) == SINGLE and len(fake.PROJ_PENDING_CALLS) == SINGLE
    torch.testing.assert_close(out_m, out_r, rtol=1e-4, atol=1e-5)
    assert_stock_close(model, grads_m, ref, grads_r)


def _fake_gbr():
    """Turbo's ``gated_bias_residual`` as the glue tests' fake: ``resid + gate * (y + bias)``, the residual possibly as two parts."""
    import types as _types

    seen = []

    def gated_bias_residual(resid, y, gate, bias=None, split=None, resid2=None):
        seen.append(
            dict(bias=None if bias is None else tuple(bias.shape), split=split, pair=resid2 is not None)
        )
        if resid2 is not None:
            resid = torch.cat((resid, resid2), dim=1)
        out = resid + gate.unsqueeze(1) * (y if bias is None else y + bias)
        return out if split is None else (out[:, :split].clone(), out[:, split:].clone())

    return (
        _types.SimpleNamespace(
            gated_bias_residual=gated_bias_residual, gated_bias_residual_shape_error=lambda *a: None
        ),
        seen,
    )


@pytest.mark.parametrize("mode", ["pair", "joint"])
def test_the_gated_residual_takes_the_whole_proj_outs_output_and_its_bias(fresh_options, l1_fake, mode):
    """``fused_gated_residual`` on a linear1 block: the op gets the whole ``proj_out``'s output without the bias and the whole
    ``proj_out``'s bias (there is no ``proj_out_attn``); the result is the stock expression's. (``single_gated_outputs`` is called
    on its own here, with one whole residual: what a block hands it with the LayerNorm op is the next test.)
    """
    fake, ops, _rope = l1_fake
    model = build(flux(seed=14), **MXFP6, **ON)
    block = model.single_transformer_blocks[0]
    gbr, seen = _fake_gbr()
    g = torch.Generator().manual_seed(1)
    b, text, s = 2, 6, 22
    x = torch.randn(b, s, DIM, generator=g)
    attn = torch.randn(b, s, DIM, generator=g, requires_grad=True)
    gate = torch.randn(b, DIM, generator=g)
    resid = torch.randn(b, s, DIM, generator=g)
    first = fused_single_mlp._linear1_first(block, ops, x, False)
    assert first.pending is not None
    residual = resid
    text_len = None if mode == "joint" else text
    out, fresh = fused_single_mlp.single_gated_outputs(
        block, ops, gbr, x, attn, gate, residual, text_len, first=first, linear1=True
    )
    with torch.no_grad():
        act = torch.nn.functional.gelu(block.linear1(x)[..., QKV:], approximate="tanh")
        expect = resid + gate.unsqueeze(1) * block.proj_out(torch.cat([attn, act], dim=2))
    got = out if mode == "joint" else torch.cat(out, dim=1)
    torch.testing.assert_close(got, expect, rtol=1e-4, atol=1e-5)
    assert fresh is True and seen[0]["bias"] == (DIM,)  # proj_out's own bias, whole
    assert seen[0]["pair"] is False
    got.sum().backward()
    assert attn.grad is not None


def _gated_residual_stack(monkeypatch, ops):
    """The fakes ``fused_gated_residual`` needs next to ``ln_stack``'s: ``gated_bias_residual`` (which records whether the residual came
    as two parts) and the dual-block ``gated_residual_adaln`` that ``fused_adaln_dual`` calls. Returns the call records.
    """
    gbr, seen = _fake_gbr()
    ops.gated_bias_residual = gbr.gated_bias_residual
    ops.gated_bias_residual_shape_error = gbr.gated_bias_residual_shape_error

    def gated_residual_adaln(x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, eps):
        outs = []
        for x, a, g, sc, h in ((x_i, a_i, g_i, s_i, h_i), (x_t, a_t, g_t, s_t, h_t)):
            x1 = x + g[:, None] * a
            outs += [
                x1,
                torch.nn.functional.layer_norm(x1, x1.shape[-1:], eps=eps) * (1 + sc[:, None]) + h[:, None],
            ]
        return outs[0], outs[1], outs[2], outs[3]

    ops.gated_residual_adaln = gated_residual_adaln
    utils = types.ModuleType("primus_turbo.pytorch.core.utils")
    utils.is_gfx950 = lambda: True
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.core.utils", utils)
    return seen


def test_with_the_layernorm_op_the_residual_of_a_linear1_block_stays_one_tensor(
    fresh_options, ln_stack, monkeypatch
):
    """``fused_ln_modulate_bwd`` hands the single block's residual over as the text rows and the image rows (``res_rows``) only together
    with the two-alias split of the modulated stream. ``fused_linear1`` leaves the stream one consumer, so the op gives one alias and
    the residual stays one joined tensor: ``gated_bias_residual`` gets no ``resid2`` from a linear1 block, where the block without the
    key passes the halves. Run through the blocks (the pair mode); outputs and gradients equal the unfused model's.
    """
    _fake, ops, _rope, calls = ln_stack
    seen = _gated_residual_stack(monkeypatch, ops)
    glue = {"fused_gated_residual": True, "fused_adaln_dual": True, "fused_mlp": True}
    ref = build(flux(seed=17), **MXFP6, **{FLUX: {**BASE_LN[FLUX], **glue}})
    out_r, grads_r = run(ref)
    ref_singles = [
        c for c in seen if c["split"] is not None
    ]  # the double blocks' feed-forwards pass no split
    assert len(ref_singles) == SINGLE and all(c["pair"] for c in ref_singles)  # halves, without the key
    assert calls[SPLIT_OP] == SINGLE
    seen.clear()
    calls.clear()
    options.reset_for_tests()
    model = build(flux(seed=17), **MXFP6, **{FLUX: {**ON_LN[FLUX], **glue}})
    out_m, grads_m = run(model)
    singles_calls = [c for c in seen if c["split"] is not None]
    assert len(singles_calls) == SINGLE and not any(c["pair"] for c in singles_calls)
    assert all(c["bias"] == (DIM,) for c in singles_calls)  # proj_out's own bias, whole
    assert calls[SPLIT_OP] == 0
    torch.testing.assert_close(out_m, out_r, rtol=1e-4, atol=1e-5)
    assert_stock_close(model, grads_m, ref, grads_r)


# ---- BF16 autocast and per-block compile ---------------------------------------------------------------------------------------


def test_fp32_masters_under_bf16_autocast_give_the_ops_bf16_operands_and_the_gradients_reach_the_masters(
    fresh_options, l1_fake, monkeypatch
):
    """The production configuration: FP32 master weights, BF16 activations, BF16 autocast. The producer and the consumer get BF16
    operands (the fake's ``mm`` raises on a dtype mismatch, so an uncast FP32 weight would fail), the output is BF16, and the
    differentiable casts bring the gradient of ``linear1`` and of ``proj_out`` back to their FP32 masters."""
    fake, ops, _rope = l1_fake
    block = build(flux(seed=15), **MXFP6, **ON).single_transformer_blocks[0]
    assert (
        block.linear1.weight.dtype == block.linear1.bias.dtype == block.proj_out.weight.dtype == torch.float32
    )
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: dtype == torch.bfloat16)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 22, DIM, generator=g).bfloat16().requires_grad_(True)
    attn = torch.randn(2, 22, DIM, generator=g).bfloat16().requires_grad_(True)
    gate = torch.randn(2, DIM, generator=g).bfloat16()
    with monkeypatch.context() as autocast:  # what ``torch.autocast("cuda", dtype=torch.bfloat16)`` reports on a GPU
        autocast.setattr(torch, "is_autocast_enabled", lambda device=None: device == "cuda")
        autocast.setattr(torch, "get_autocast_dtype", lambda device=None: torch.bfloat16)
        first = fused_single_mlp._linear1_first(block, ops, x, False)
        assert first.pending is not None  # the op took the call
        out = fused_single_mlp.single_mlp_out(block, ops, x, attn, gate, first=first, linear1=True)
    assert fake.LINEAR_ACT_CALLS[-1]["dtype"] == torch.bfloat16 and len(fake.PROJ_PENDING_CALLS) == 1
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
    out.float().pow(2).sum().backward()
    for param in (block.linear1.weight, block.linear1.bias, block.proj_out.weight, block.proj_out.bias):
        assert param.grad is not None and param.grad.dtype == torch.float32 and param.grad.abs().sum() > 0
    assert x.grad is not None and attn.grad is not None


def test_the_linear1_blocks_trace_under_fullgraph_per_block_compile(fresh_options, l1_fake):
    """Per-block ``torch.compile(fullgraph=True)`` over the bound blocks: one graph for the double blocks and one for the single blocks
    (a graph break raises), none again on the second step, and the output and every gradient equal the eager model's.
    """
    _fake, _ops, rope = l1_fake

    class NoRecord:  # the rope op's call record is a list that grows between calls: a guard on its length, so a recompile per call
        def append(self, item):
            pass

    rope.calls = NoRecord()
    ref = build(flux(seed=16), **MXFP6, **ON)
    out_r, grads_r = run(ref)
    options.reset_for_tests()
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return aot_autograd(fw_compiler=lambda g, _: g.forward)(gm, example_inputs)

    model = build(flux(seed=16), **MXFP6, **ON)
    model.prepare_for_compile()
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))
    model.train()
    out_m, grads_m = run(model)
    assert len(graphs) == 2  # the double blocks, the single blocks
    torch.testing.assert_close(out_m, out_r, rtol=1e-5, atol=1e-6)
    assert_stock_close(model, grads_m, ref, grads_r, rtol=1e-4, atol=1e-6)
    run(model)
    assert len(graphs) == 2  # nothing compiles again


# ---- the A6W4 forward ----------------------------------------------------------------------------------------------------------


#: A6W4's operand rules need in-features a multiple of 1024: width 8 x 128 = 1024, MLP 4096, 2 single blocks
A6W4_CFG = dict(
    in_channels=64,
    num_layers=1,
    num_single_layers=2,
    attention_head_dim=128,
    num_attention_heads=8,
    joint_attention_dim=256,
    pooled_projection_dim=256,
    axes_dims_rope=(16, 56, 56),
    guidance_embeds=False,
)
A6W4 = {PREC: {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_fprop_weight": "mxfp4"}}
A6W4_SWITCH = {PREC: {**A6W4[PREC], "fprop_switch_step": 3}}


def a6w4_flux(seed):
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    torch.manual_seed(seed)
    return PrimusFluxTransformer(**A6W4_CFG)


@pytest.fixture
def a6w4_l1_fake(monkeypatch):
    """``l1_fake`` with a ``Float6QuantConfig`` that has ``fprop_weight_format`` (the A6W4 forward)."""
    module = fw.install(monkeypatch, with_fprop_weight=True)
    ops = sys.modules["primus_turbo.pytorch.ops"]
    ops.dit_qk_norm_rope = RefOp()
    fused_single_mlp.reset_calls()
    return module


def test_the_a6w4_forward_runs_linear1_on_the_whole_weight_without_main_grad_arguments(
    fresh_options, a6w4_l1_fake
):
    """``fused_linear1`` with ``mxfp6_fprop_weight: mxfp4``: the op gets the one ``[3 * 1024 + 4096, 1024]`` weight, the A6W4 config
    and no ``main_grad`` argument (the A6W4 ops write no weight gradient into ``main_grad``); the model equals the unfused A6W4 block
    (``fused_single_mlp`` with ``proj_out`` whole) in output and every gradient."""
    fake = a6w4_l1_fake
    ref = build(a6w4_flux(seed=3), **A6W4, **BASE)
    out_r, grads_r = run(ref)
    fake.reset()
    options.reset_for_tests()
    model = build(a6w4_flux(seed=3), **A6W4, **ON)
    out_m, grads_m = run(model)
    assert len(fake.LINEAR_ACT_CALLS) == A6W4_CFG["num_single_layers"]
    for call in fake.LINEAR_ACT_CALLS:
        assert call["weight"] == (3 * 1024 + 4096, 1024) and call["bias"] == (4096,)
        assert turbo.is_a6w4(call["config"])
        assert (
            call["fuse"] is None and call["wgrad_overwrite"] is None and call["bgrad_into_main_grad"] is True
        )
    assert len(fake.PROJ_PENDING_CALLS) == A6W4_CFG["num_single_layers"]
    for call in fake.PROJ_PENDING_CALLS:  # proj_out whole, one GEMM over [attention | activation]
        assert call["w_o"] == (1024, 1024 + 4096) and call["fuse"] is None and call["wgrad_overwrite"] is None
        assert turbo.is_a6w4(call["config"])
    torch.testing.assert_close(out_m, out_r, rtol=1e-4, atol=1e-5)
    assert_stock_close(model, grads_m, ref, grads_r)


@pytest.mark.parametrize("backend", [None, "default", "flydsl"])
def test_the_a6w4_forward_needs_no_hybrid_backend_and_the_a6w6_forward_does(fresh_options, backend):
    """The hybrid backend is the A6W6 recipe's layout: ``fused_linear1`` refuses any other backend there, and takes the A6W4 forward
    (``mxfp6_fprop_weight: mxfp4``, which has no hybrid backend and refuses it) on ``default`` or ``flydsl``, at setup and in the
    trainer's checks."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    precision = {k: v for k, v in A6W4[PREC].items() if k != "mxfp6_backend"}
    if backend is not None:
        precision["mxfp6_backend"] = backend
    options.load({PREC: precision, **ON})
    fused_linear1.check_options()  # the A6W4 forward: accepted whatever the (valid) backend
    DiffusersTrainer._validate_run_options(_trainer_args())
    options.reset_for_tests()
    a6w6 = {**precision, "mxfp6_fprop_weight": "mxfp6", "mxfp6_backend": backend or "default"}
    options.load({PREC: a6w6, **ON})
    with pytest.raises(
        ValueError, match=rf"{KEY} needs {PREC}\.mxfp6_backend: flydsl_hybrid \(got {backend or 'default'}\)"
    ):
        fused_linear1.check_options()
    with pytest.raises(ValueError, match=f"{KEY} needs {PREC}.mxfp6_backend: flydsl_hybrid"):
        DiffusersTrainer._validate_run_options(_trainer_args())


@pytest.mark.parametrize("prequantized", [False, True])
def test_a_turbo_without_the_a6w4_ops_of_linear1_is_refused_at_build(
    fresh_options, a6w4_l1_fake, prequantized
):
    """The A6W4 ``fused_linear1`` calls ``linear_act_fp6`` and ``mlp_proj_fp6`` over a pending activation: a Turbo without their A6W4
    branches (and, with the pre-quantized gather, the forms that read the gathered planes) is refused at build, naming the op.
    """
    registered = a6w4_l1_fake.A6W4_OPS_REGISTERED
    for label in ("linear_act_fp6", "mlp_proj_fp6 over a pending activation"):
        branch, planes = turbo.A6W4_FUSED_OPS[label]
        names = [branch, planes] if prequantized else [branch]
        for name in names:
            registered.discard(name)
            with pytest.raises(
                ValueError, match=rf"{KEY} with the A6W4 forward.*{label}.*primus_turbo::{name}"
            ):
                _build_a6w4_linear1(prequantized, a6w4_l1_fake)
            registered.add(name)
    _build_a6w4_linear1(prequantized, a6w4_l1_fake)  # every op registered: accepted


def _build_a6w4_linear1(prequantized, fake):
    options.reset_for_tests()
    precision = {PREC: {**A6W4[PREC], **({"mxfp6_prequant_gather": True} if prequantized else {})}}
    if prequantized:  # the gather's weight class, as the swap marks each mxfp6 linear with it
        module = types.ModuleType("primus_turbo.pytorch.ops.mxfp6_prequant")
        module.MXFP6A6W4PrequantizedWeight = type("MXFP6A6W4PrequantizedWeight", (torch.Tensor,), {})
        sys.modules["primus_turbo.pytorch.ops"].mxfp6_prequant = module
    return build(a6w4_flux(seed=5), **precision, **ON)


def _build_line(caplog, model, **sections):
    """The one build line of the first linear (``fused_linear1``) the build of ``model`` logs."""
    with caplog.at_level(logging.INFO):
        build(model, **sections)
    lines = [
        r.getMessage() for r in caplog.records if "fused Flux single-block first linear" in r.getMessage()
    ]
    assert len(lines) == 1, lines
    return lines[0]


def test_the_build_line_says_the_pack_key_has_no_effect_with_linear1_under_a6w6_only(
    fresh_options, l1_fake, a6w4_l1_fake, caplog
):
    """Under A6W6 Turbo's ``mlp_proj_fp6`` ignores ``merged_act_pack`` on the unsplit path, so the line says the key changes nothing;
    under the A6W4 forward the argument selects the one-launch pack, so the line says the attention output is packed with the
    activation. The same key, the same ``fused_linear1``: the line follows the recipe."""
    line = _build_line(caplog, flux(seed=9), **MXFP6, **ON_PACK)
    assert (
        "fused_single_act_pack is set and has no effect on the output or the op calls with fused_linear1 under A6W6"
        in line
    )
    assert "the attention output is packed with the activation" not in line

    caplog.clear()
    options.reset_for_tests()
    line = _build_line(caplog, a6w4_flux(seed=5), **A6W4, **ON_PACK)
    assert "; the attention output is packed with the activation (fused_single_act_pack)" in line
    assert "no effect" not in line

    caplog.clear()
    options.reset_for_tests()
    line = _build_line(caplog, a6w4_flux(seed=5), **A6W4, **ON)
    assert "fused_single_act_pack" not in line  # the key is off: neither sentence


def test_linear1_of_the_a6w4_forward_can_switch_to_fp8(fresh_options, a6w4_l1_fake, monkeypatch):
    """The A6W4 -> FP8 switch flips ``linear1`` of every single block: it carries the swap mark and an ``fp8_config`` (``split_proj_out.linear_like``
    copies them from ``proj_mlp``), so ``FpropSwitchSchedule`` finds it, and it has the ``fprop_override`` the fused op reads; a ``linear1`` that did not
    switch would keep running ``linear_act_fp6`` (A6W4) after the switch."""
    from primus.backends.diffusion.diffusers.quantization.schedule import (
        FpropSwitchSchedule,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
        fake_delayed_scaling as fds,
    )
    from tests.unit_tests.backends.diffusion.diffusers.quantization import (
        test_a6w4_fp8_switch as sw,
    )

    # the FP8 pieces of the switch (``Float8QuantConfig``, delayed scaling, ``gemm_fp8``) on the fake Turbo of this file
    lp = sys.modules["primus_turbo.pytorch.core.low_precision"]
    core, ops = sys.modules["primus_turbo.pytorch.core"], sys.modules["primus_turbo.pytorch.ops"]
    monkeypatch.setattr(lp, "Float8QuantConfig", sw.Float8QuantConfig, raising=False)
    monkeypatch.setattr(lp, "ScalingGranularity", sw.ScalingGranularity, raising=False)
    monkeypatch.setattr(lp, "ScalingStrategy", sw.ScalingStrategy, raising=False)
    for name, obj in zip(
        sw.CORE_NAMES, (fds.DelayedScaling, fds.make_forward_state, fds.preserve_delayed_scaling)
    ):
        monkeypatch.setattr(core, name, obj, raising=False)
    monkeypatch.setattr(ops, "gemm_fp8", sw.gemm_fp8, raising=False)
    model = build(a6w4_flux(seed=3), **A6W4_SWITCH, **ON)
    switchable = dict(FpropSwitchSchedule._switchable(model))
    for i in range(A6W4_CFG["num_single_layers"]):
        linear1 = model.single_transformer_blocks[i].linear1
        assert switchable.get(f"single_transformer_blocks.{i}.linear1") is linear1
        assert linear1.fp8_config is not None and hasattr(linear1, "fprop_override")
        assert not turbo.forward_switched(linear1)
