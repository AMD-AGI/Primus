###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_flux.joint_single_stream``: the single blocks on one joint text + image tensor, CPU, tiny 256-aligned
Flux, a fake Primus-Turbo.

What these tests defend is the wiring and the equivalence with the pair mode: the key is declared default off and its hook
sits right after ``fused_single_mlp``; a request that cannot be honoured raises at build (never a silently ignored key); with
the key on every single block is called with ``encoder_hidden_states=None`` and one contiguous joint tensor, the model
concatenates once and slices once, and the output and every gradient equal the pair-mode model bit for bit (the same
arithmetic on the same values; the real kernels and the compiled graph are not run here: they need a GPU run of the model
with the key on); the folded gated residual gets no split in this mode; the block list the stand-in swaps out is back after the call, also after an
error; the pair mode of the bound block is unchanged.
"""

import copy
from collections import Counter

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
    fused_ops,
    fused_single_mlp,
    joint_single,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_glue import (  # noqa: E402,F401
    BASE,
    GLUE,
    glue_fake,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_ln_modulate_bwd import (  # noqa: E402
    OP,
    install_rows_ops,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_single_mlp import (  # noqa: E402,F401
    MXFP6,
    batch,
    flux,
    run,
    singles,
    turbo_fake,
)

FLUX = "primus_diffusion_flux"
HOOKS = ("quantization", "flux_fused_mlp", "flux_fused_single_mlp", "flux_joint_single_stream")
JOINT = {**BASE, "joint_single_stream": True}
JOINT_GLUE = {**GLUE, "joint_single_stream": True}


def build(model, names=HOOKS, **sections):
    """The quantization, double-block, single-block and joint-stream hooks in order (what the trainer runs); ``names`` adds
    others (``activation_checkpointing``)."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in names), key=lambda h: h.order)
    assert [h.name for h in hooks] == list(names)
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
    return model


@pytest.fixture
def block_inputs(monkeypatch):
    """Records the arguments every bound single block is called with: ``(hidden_states shape, contiguous, encoder_hidden_states is None)``."""
    seen = []
    real = fused_single_mlp.single_block_forward

    def spy(*args, **kwargs):
        inner = real(*args, **kwargs)

        def forward(self, hidden_states, encoder_hidden_states, temb, *rest, **more):
            seen.append(
                (tuple(hidden_states.shape), hidden_states.is_contiguous(), encoder_hidden_states is None)
            )
            return inner(self, hidden_states, encoder_hidden_states, temb, *rest, **more)

        return forward

    monkeypatch.setattr(fused_single_mlp, "single_block_forward", spy)
    return seen


# ---- registration, default off --------------------------------------------------------------------------------


def test_the_key_is_declared_default_off_and_the_hook_follows_fused_single_mlp(fresh_options):
    models.load_all(strict=True)
    components.load_all()
    hooks = {h.name: h.order for h in extension_points.model_build_hooks}
    assert hooks["flux_fused_single_mlp"] < hooks["flux_joint_single_stream"] < 250  # LoRA is 250
    assert joint_single.JOINT_SINGLE_HOOK_ORDER == hooks["flux_joint_single_stream"] == 216
    assert list(hooks.values()).count(216) == 1
    assert sum(1 for h in extension_points.model_build_hooks if h.name == "flux_joint_single_stream") == 1
    assert joint_single.option() is False
    options.load({FLUX: {"joint_single_stream": True}})
    options.validate()  # declared: no "unknown option" failure
    assert joint_single.option() is True


def test_without_the_key_nothing_changes(fresh_options, glue_fake, block_inputs):
    model = build(flux(seed=1), **MXFP6, **{FLUX: BASE})
    assert "forward" not in vars(model) and not joint_single.is_installed(model)
    run(model)
    assert block_inputs and all(not none for _, _, none in block_inputs)  # every call is the pair mode


# ---- refusals -------------------------------------------------------------------------------------------------


def test_the_key_needs_fused_single_mlp(fresh_options, glue_fake):
    options.load({FLUX: {"joint_single_stream": True}})
    model = flux(seed=2)
    with pytest.raises(ValueError, match="also turn on .*fused_single_mlp"):
        joint_single.check_model(model)


def test_a_single_block_that_is_not_bound_is_refused(fresh_options, glue_fake):
    model = build(flux(seed=3), **MXFP6, **{FLUX: BASE})
    options.load({FLUX: {**BASE, "joint_single_stream": True}})
    delattr(singles(model)[1], fused_single_mlp.JOINT_FLAG)
    with pytest.raises(ValueError, match=r"single_transformer_blocks\[1\] does not run the"):
        joint_single.check_model(model)


def test_an_existing_instance_forward_or_gradient_checkpointing_or_another_diffusers_forward_is_refused(
    fresh_options, glue_fake, monkeypatch
):
    model = build(flux(seed=4), **MXFP6, **{FLUX: BASE})
    options.load({FLUX: JOINT})
    model.gradient_checkpointing = True
    with pytest.raises(ValueError, match="gradient checkpointing"):
        joint_single.check_model(model)
    model.gradient_checkpointing = False
    with monkeypatch.context() as local:
        local.setattr(fused_forwards, "MODEL_FORWARD_DIGEST", "0" * 64)
        with pytest.raises(ValueError, match="this forward differs"):
            joint_single.check_model(model)
    model.forward = lambda *a, **k: None
    with pytest.raises(ValueError, match="already has an instance forward"):
        joint_single.check_model(model)


def test_lora_is_refused(fresh_options, glue_fake):
    model = build(flux(seed=5), **MXFP6, **{FLUX: BASE})
    options.load({FLUX: JOINT, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="not supported with LoRA"):
        joint_single.JointSingleStreamBuildHook().apply(model, None)


def test_the_pinned_digest_matches_the_installed_diffusers():
    from diffusers import FluxTransformer2DModel

    stock = FluxTransformer2DModel.forward
    assert fused_forwards.digest(getattr(stock, "__wrapped__", stock)) == fused_forwards.MODEL_FORWARD_DIGEST


def test_a_call_with_controlnet_single_block_samples_or_diffusers_checkpointing_raises(
    fresh_options, glue_fake
):
    model = build(flux(seed=6), **MXFP6, **{FLUX: JOINT})
    latents, t, cond = batch()
    img_ids, txt_ids = model._ids(latents, cond, cond["encoder_hidden_states"].shape[1])
    call = dict(
        hidden_states=latents,
        timestep=t,
        pooled_projections=cond["pooled_projections"],
        encoder_hidden_states=cond["encoder_hidden_states"],
        img_ids=img_ids,
        txt_ids=txt_ids,
        return_dict=False,
    )
    with pytest.raises(ValueError, match="controlnet_single_block_samples is not supported"):
        model(**call, controlnet_single_block_samples=[torch.zeros(2, 16, 256)])
    model.gradient_checkpointing = True
    with pytest.raises(ValueError, match="gradient checkpointing"):
        model(**call)
    model.gradient_checkpointing = False
    assert isinstance(model.single_transformer_blocks, torch.nn.ModuleList)  # restored after the errors
    model(**call)


# ---- what the key does ----------------------------------------------------------------------------------------


def test_the_joint_model_equals_the_pair_mode_model(fresh_options, glue_fake, block_inputs):
    ref_out, ref_grads = run(build(flux(seed=7), **MXFP6, **{FLUX: BASE}))
    options.reset_for_tests()
    block_inputs.clear()
    model = build(flux(seed=7), **MXFP6, **{FLUX: JOINT})
    assert joint_single.is_installed(model)
    out, grads = run(model)

    # every single block got the joint stream: [B, text 6 + image 16, 256], contiguous, no encoder_hidden_states
    assert len(block_inputs) == len(singles(model))
    assert all(call == ((2, 22, 256), True, True) for call in block_inputs)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=0, atol=0, msg=name)
    assert isinstance(
        model.single_transformer_blocks, torch.nn.ModuleList
    )  # the stand-in is gone after the call


def test_the_folded_gated_residual_has_no_split_in_the_joint_mode(fresh_options, glue_fake):
    ref_out, ref_grads = run(build(flux(seed=8), **MXFP6, **{FLUX: GLUE}))
    options.reset_for_tests()
    glue_fake["gbr"].clear()
    model = build(flux(seed=8), **MXFP6, **{FLUX: JOINT_GLUE})
    out, grads = run(model)

    single_calls = [c for c in glue_fake["gbr"] if c["resid"][1] == 22]  # the joint residual [B, 6 + 16, H]
    assert len(single_calls) == len(singles(model))
    for call in single_calls:
        assert call["split"] is None and call["y"] == call["resid"] == (2, 22, 256) and call["bias"] == (256,)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=0, atol=0, msg=name)


def test_the_joint_block_returns_one_fresh_tensor_and_the_pair_mode_is_unchanged(fresh_options, glue_fake):
    model = build(flux(seed=9), **MXFP6, **{FLUX: JOINT_GLUE})
    block = singles(model)[0]
    temb = torch.randn(2, 256)
    joint = torch.randn(2, 22, 256)

    out = block(joint, None, temb)  # the joint mode: one tensor
    assert isinstance(out, torch.Tensor) and out.shape == joint.shape and out.is_contiguous()
    assert out.untyped_storage().data_ptr() != joint.untyped_storage().data_ptr()
    assert glue_fake["gbr"][-1]["split"] is None

    enc, hid = block(joint[:, 6:], joint[:, :6], temb)  # the pair mode (hidden_states, encoder_hidden_states)
    assert glue_fake["gbr"][-1]["split"] == 6
    torch.testing.assert_close(torch.cat([enc, hid], dim=1), out, rtol=0, atol=0)

    options.reset_for_tests()
    fallback = build(flux(seed=9), **MXFP6, **{FLUX: JOINT})  # no folded gated residual: the stock expression
    out2 = singles(fallback)[0](joint, None, temb)
    assert isinstance(out2, torch.Tensor) and out2.shape == joint.shape


def test_a_declined_gated_residual_in_the_joint_mode_is_the_stock_expression(fresh_options, glue_fake):
    ref_out, _ = run(build(flux(seed=10), **MXFP6, **{FLUX: GLUE}))
    options.reset_for_tests()
    model = build(flux(seed=10), **MXFP6, **{FLUX: JOINT_GLUE})
    glue_fake["error"] = "declined"
    glue_fake["gbr"].clear()
    out, _ = run(model)
    assert [c for c in glue_fake["gbr"] if c["resid"][1] == 22] == []
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)


def test_a_deepcopy_runs_on_its_own_parameters(fresh_options, glue_fake):
    model = build(flux(seed=11), **MXFP6, **{FLUX: JOINT})
    clone = copy.deepcopy(model)
    assert joint_single.is_installed(clone) and clone.forward.__self__ is clone
    out, _ = run(clone)
    ref, _ = run(model)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_the_joint_stream_with_fused_ln_modulate_bwd_equals_the_pair_mode(
    fresh_options, turbo_fake, monkeypatch
):
    """``fused_ln_modulate_bwd`` hands the single block's LayerNorm + modulation to ``adaln_modulate_bsh_rows_alias``, whose residual is an
    alias of the stream; the stream is the graph input in the joint mode, the concatenation in the pair mode.
    """
    calls = Counter()
    install_rows_ops(monkeypatch, calls)
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    hooks = ("flux_fused_ops", *HOOKS)

    def build_ln(model, **sections):
        options.load(sections)
        models.load_all(strict=True)
        components.load_all()
        chosen = sorted(
            (h for h in extension_points.model_build_hooks if h.name in hooks), key=lambda h: h.order
        )
        for h in chosen:
            if h.applies(model, None):
                h.apply(model, None)
        return model

    keys = {"fused_ln_modulate_bwd": True, "fused_single_mlp": True}
    ref_out, ref_grads = run(build_ln(flux(seed=12), **MXFP6, **{FLUX: keys}))
    pair_calls = calls[OP]
    options.reset_for_tests()
    model = build_ln(flux(seed=12), **MXFP6, **{FLUX: {**keys, "joint_single_stream": True}})
    assert joint_single.is_installed(model)
    out, grads = run(model)
    assert calls[OP] == 2 * pair_calls > 0  # the same ops ran, once per block, in both runs
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=0, atol=0, msg=name)


def test_the_joint_stream_traces_under_fullgraph_per_block_compile(fresh_options, glue_fake):
    """Per-block ``torch.compile(fullgraph=True)`` with the joint stream and the folded gated residual: one graph for the double
    blocks and one for the single blocks (a graph break raises), none again on the second step, and the output and every
    gradient equal the eager joint model's."""
    ref_out, ref_grads = run(build(flux(seed=13), **MXFP6, **{FLUX: JOINT_GLUE}))
    options.reset_for_tests()
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return aot_autograd(fw_compiler=lambda g, _: g.forward)(gm, example_inputs)

    model = build(flux(seed=13), **MXFP6, **{FLUX: JOINT_GLUE})
    assert joint_single.is_installed(model)
    model.prepare_for_compile()
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))
    model.train()
    out, grads = run(model)
    assert len(graphs) == 2  # the double blocks, the single blocks
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for name, g in grads.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)
    run(model)
    assert len(graphs) == 2  # nothing compiles again


def test_the_joint_stream_runs_under_activation_checkpointing_and_equals_the_run_without(
    fresh_options, glue_fake
):
    """``primus_diffusion_parallel.activation_checkpointing`` wraps every double and single block in a checkpoint: the
    single blocks still get the one joint tensor (the wrapper passes ``encoder_hidden_states=None`` on), the recompute runs
    the folded gated residual again, and the output and every gradient equal the run without checkpointing."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )

    ref_out, ref_grads = run(build(flux(seed=14), **MXFP6, **{FLUX: JOINT_GLUE}))
    options.reset_for_tests()
    glue_fake["gbr"].clear()
    names = (*HOOKS, "activation_checkpointing")
    model = build(
        flux(seed=14),
        names,
        **MXFP6,
        **{FLUX: JOINT_GLUE},
        primus_diffusion_parallel={"activation_checkpointing": True},
    )
    assert all(isinstance(b, CheckpointWrapper) for b in model.single_transformer_blocks)
    assert joint_single.is_installed(model)
    out, grads = run(model)

    joint_calls = [c for c in glue_fake["gbr"] if c["resid"][1] == 22 and c["split"] is None]
    assert len(joint_calls) >= len(model.single_transformer_blocks)  # the recompute calls the op again
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    stripped = {name.replace("_checkpoint_wrapped_module.", ""): g for name, g in grads.items()}
    assert stripped.keys() == ref_grads.keys()
    for name, g in stripped.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)
