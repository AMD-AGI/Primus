###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux parity against the native (BFL-port) model, CPU, tiny config.

P0 state-dict round trip, P1 TorchTitan init bit-exactness, P2 forward/backward numerics (fp32 per block and whole model,
bf16 whole model), plus the full-size meta-device structure checks (418 quantizable linears <-> native's 228, parameter
count). The native modules are imported only here and in the harness, with every ``FLUX_*`` flag off (asserted)."""

import importlib

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("triton")  # the native layers module imports triton at import time

from diffusion_parity import flux as parity  # noqa: E402

from primus.backends.diffusion.diffusers.models.flux import convert  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

CFG = tm.FLUX_CONFIG
parity.assert_native_flags_off()
from primus.backends.diffusion.models.flux import layers as native_layers  # noqa: E402
from primus.backends.diffusion.models.flux.model import (  # noqa: E402
    Flux,
    flux_1_schnell_params,
)

parity.assert_native_flags_off()  # after the import: the module-level flags the native code read are all off


def _randomize(model, seed=0, std=0.2):
    """Non-trivial weights everywhere (the real init zeroes modulation and the final layer, which hides bugs)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std)
        for m in model.modules():
            if isinstance(m, torch.nn.RMSNorm):
                m.weight.copy_(1 + 0.2 * torch.randn(m.weight.shape, generator=g))
    return model


def _pair(eps=1e-6, dtype=torch.float32, guidance=False, seed=0):
    torch.manual_seed(seed)
    m = PrimusFluxTransformer(**{**CFG, "guidance_embeds": guidance})
    m.set_qk_norm_eps(eps)
    _randomize(m, seed)
    m = m.to(dtype)
    return m, parity.build_native_from_diffusers(m)


def _inputs(dtype, guidance=False):
    latents, t, cond = tm.flux_batch(dtype=dtype)
    g = torch.full((2,), 3.5, dtype=dtype) if guidance else None
    return latents, t, cond, g


# ---- flags ---------------------------------------------------------------------------------------
def test_native_flags_are_off_and_the_assert_fires(monkeypatch):
    for name in (
        "FUSED_NORM_ROPE",
        "FUSED_DGELU_LEGPACK",
        "FUSED_DGELU_MLP",
        "FWD_GELU_PACK",
        "GATE_DGATE",
        "ATTN_REGION",
        "LN_MOD_BWD",
    ):
        assert getattr(native_layers, name) is False
    monkeypatch.setenv("FLUX_FUSED_NORM_ROPE", "1")
    with pytest.raises(RuntimeError, match="FLUX_FUSED_NORM_ROPE"):
        parity.assert_native_flags_off()
    monkeypatch.setenv("FLUX_FUSED_NORM_ROPE", "0")
    parity.assert_native_flags_off()
    monkeypatch.setattr(native_layers, "ATTN_REGION", True)
    with pytest.raises(RuntimeError, match="ATTN_REGION"):
        parity.assert_native_flags_off()
    monkeypatch.setattr(native_layers, "ATTN_REGION", False)
    native_attention = importlib.import_module("primus.backends.diffusion.attention.attention")

    monkeypatch.setattr(native_attention, "_ATTENTION_BACKEND", "flash_attn_aiter")
    with pytest.raises(RuntimeError, match="_ATTENTION_BACKEND"):
        parity.assert_native_flags_off()


def test_pinned_attention_sets_sdpa_and_restores():
    native_attention = importlib.import_module("primus.backends.diffusion.attention.attention")

    native_attention.set_attention_backend("auto")
    with parity.pinned_attention():
        assert native_attention.get_attention_backend() == "sdpa"
    assert native_attention.get_attention_backend() == "auto"


# ---- P0: state dict ------------------------------------------------------------------------------
@pytest.mark.parametrize("guidance", [False, True])
def test_p0_native_diffusers_native_round_trip_bit_exact(guidance):
    m, native = _pair(guidance=guidance)
    nsd = {k: v.clone() for k, v in native.state_dict().items()}
    diff = convert.native_to_diffusers(nsd)
    assert set(diff) == set(m.state_dict()) and all(
        torch.equal(diff[k], v) for k, v in m.state_dict().items()
    )
    back = convert.diffusers_to_native(diff)
    assert set(back) == set(nsd) and all(torch.equal(back[k], nsd[k]) for k in nsd)


# ---- P1: init ------------------------------------------------------------------------------------
@pytest.mark.parametrize("guidance", [False, True])
@pytest.mark.parametrize("seed", [0, 1234])
def test_p1_torchtitan_init_is_bit_exact(guidance, seed):
    cfg = {**CFG, "guidance_embeds": guidance}
    native = Flux(parity.native_params_from_diffusers(PrimusFluxTransformer(**cfg).config, None))
    # native init sequence (registrations/flux.py:_build_flux_dit): construct, reseed, init_weights
    torch.manual_seed(seed)
    native.init_weights()
    expected = convert.native_to_diffusers(native.state_dict())
    model = PrimusFluxTransformer(**cfg)
    torch.manual_seed(999)  # a different RNG state: the seed argument must reset it
    model.init_weights(seed)
    got = model.state_dict()
    assert set(got) == set(expected)
    bad = [k for k in expected if not torch.equal(got[k], expected[k])]
    assert not bad, bad[:5]
    # the init is not the trivial one: xavier weights are non-zero, modulation zero
    assert got["transformer_blocks.0.ff.net.0.proj.weight"].abs().max() > 0
    assert not got["norm_out.linear.weight"].any()


def test_p1_load_with_seed_matches_native_and_a_larger_shape():
    cfg = dict(
        CFG,
        num_layers=3,
        num_single_layers=4,
        attention_head_dim=16,
        num_attention_heads=3,
        axes_dims_rope=(4, 6, 6),
    )
    native = Flux(parity.native_params_from_diffusers(PrimusFluxTransformer(**cfg).config, None))
    torch.manual_seed(5)
    native.init_weights()
    model = PrimusFluxTransformer.load({"arch": cfg, "seed": 5, "init_device": "cpu", "qk_norm_eps": None})
    expected = convert.native_to_diffusers(native.state_dict())
    assert all(torch.equal(model.state_dict()[k], v) for k, v in expected.items())


# ---- P2: numerics --------------------------------------------------------------------------------
@pytest.mark.parametrize("eps", [1e-6, None], ids=["eps1e-6", "epsNone"])
@pytest.mark.parametrize("guidance", [False, True])
def test_p2_fp32_forward_per_block_and_model(eps, guidance):
    m, native = _pair(eps=eps, guidance=guidance)
    latents, t, cond, g = _inputs(torch.float32, guidance)
    rep = parity.compare(m.eval(), native.eval(), latents, t, cond, g)
    assert rep.output_rel < 1e-4 and rep.output_max_abs < 1e-4, rep
    assert max(rep.double_img_rel + rep.double_txt_rel + rep.single_rel) < 1e-4, rep
    assert len(rep.double_img_rel) == 1 and len(rep.single_rel) == 1
    assert rep.output_max_abs > 0  # genuinely different code paths, not the same module twice


@pytest.mark.parametrize("eps", [1e-6, None], ids=["eps1e-6", "epsNone"])
def test_p2_fp32_backward_input_and_parameter_grads(eps):
    m, native = _pair(eps=eps)
    latents, t, cond, g = _inputs(torch.float32)
    rep = parity.compare_grads(m, native, latents, t, cond, g)
    assert rep.input_rel < 1e-4 and rep.param_max_rel < 1e-4, rep


@pytest.mark.parametrize("which", [0, -1], ids=["first_parameter", "last_parameter"])
def test_p2_a_parameter_gradient_that_is_nan_is_the_worst_one(which):
    """``if r > worst`` is false for a nan, so the worst parameter gradient skipped it; a hook on one parameter makes
    only that gradient nan and leaves the input gradient and every other parameter as they are."""
    m, native = _pair()
    latents, t, cond, g = _inputs(torch.float32)
    clean = parity.compare_grads(m, native, latents, t, cond, g)
    assert clean.param_max_rel < 1e-4
    name, param = list(m.named_parameters())[which]
    handle = param.register_hook(lambda grad: grad * float("nan"))
    try:
        rep = parity.compare_grads(m, native, latents, t, cond, g)
    finally:
        handle.remove()
    assert rep.input_rel < 1e-4  # the forward and the input gradient are untouched
    assert rep.worst_param == name and rep.param_max_rel != rep.param_max_rel  # nan


def test_p2_eps_matters_and_is_what_the_option_switches():
    """Same weights, eps 1e-6 vs None (fp32 compute eps 1.2e-7): the outputs differ measurably, and each matches the
    native model built with the same eps."""
    latents, t, cond, _ = _inputs(torch.float32)
    outs = {}
    for eps in (1e-6, None):
        m, native = _pair(eps=eps)
        rep = parity.compare(m.eval(), native.eval(), latents, t, cond)
        assert rep.output_rel < 1e-4, (eps, rep)
        with torch.no_grad():
            outs[eps] = m.predict(latents, t, cond)
    assert not torch.equal(outs[1e-6], outs[None])


@pytest.mark.parametrize("eps", [1e-6, None], ids=["eps1e-6", "epsNone"])
@pytest.mark.parametrize("ids_dtype", [torch.float32, torch.bfloat16], ids=["ids_fp32", "ids_bf16"])
def test_p2_bf16_whole_model_cosine(eps, ids_dtype):
    m, native = _pair(eps=eps, dtype=torch.bfloat16)
    latents, t, cond, _ = _inputs(torch.bfloat16)
    rep = parity.compare(m.eval(), native.eval(), latents, t, cond, ids_dtype=ids_dtype)
    assert rep.output_cosine > 0.9999, rep


# ---- full size, meta device ----------------------------------------------------------------------
def _native_quantized_linear_names(native):
    """The 228 linears native quantizes (registrations/flux.py: double qkv/proj/mlp, single linear1/linear2)."""
    from primus.backends.diffusion.models.registrations.flux import _flux_block_kind

    return {n for n, mod in native.named_modules() if _flux_block_kind(mod, n) is not None}


def test_full_config_meta_structure_matches_native():
    with torch.device("meta"):
        model = PrimusFluxTransformer.load({"variant": "schnell", "init": "default", "init_device": "meta"})
        native = Flux(flux_1_schnell_params())
    assert model.config.num_layers == 19 and model.config.num_single_layers == 38
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in native.parameters())
    # same parameters, key for key, once converted (meta tensors carry the shapes)
    conv = convert.native_to_diffusers({k: v for k, v in native.state_dict().items()})
    assert set(conv) == set(model.state_dict()) and all(
        conv[k].shape == v.shape for k, v in model.state_dict().items()
    )
    # quantizable linears: 418 unfused <-> 228 fused native modules
    flt = model.quant_filters()
    names = [n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and flt.matches(n)]
    assert len(names) == 19 * 12 + 38 * 5 == 418
    native_names = _native_quantized_linear_names(native)
    assert len(native_names) == 228
    nsd = native.state_dict()
    produced = set()  # the unfused linears the 228 fused native weights split into
    for n in native_names:
        produced |= {
            k[: -len(".weight")]
            for k, _ in convert.convert_native_tensor(f"{n}.weight", nsd[f"{n}.weight"], 3072)
        }
    assert produced == set(names)
    # every other linear (embedders, modulation, final layer) is excluded by the filter and is not a native quantized one
    others = {n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)} - set(names)
    assert others and not (others & produced)
