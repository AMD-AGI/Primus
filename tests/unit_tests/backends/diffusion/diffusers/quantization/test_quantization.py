###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""FP8 / MXFP8 / MXFP4 swap on CPU with a fake backend (no Primus-Turbo, no GPU).

The Turbo linears themselves are tested in ``test_turbo_numerics.py`` (padding, compute dtype, the backward recipes against
a fake Primus-Turbo on CPU, and the FP8 / MXFP8 / MXFP4 linears against bf16 on a gfx950 GPU). The precision gate is in
tests/integration_tests/backends/diffusion/diffusers/quantization/.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import torch.nn as nn  # noqa: E402
from diffusers import WanTransformer3DModel  # noqa: E402

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.interface import (  # noqa: E402
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    ExtensionPoints,
    extension_points,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization.hook import (  # noqa: E402
    QUANTIZATION_HOOK_ORDER,
    QuantizationBuildHook,
    apply_precision,
    make_chooser,
)
from primus.backends.diffusion.diffusers.quantization.swap import MARK  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

SECTION = "primus_diffusion_precision"


class FakeLinear(nn.Linear):
    """Stands in for a Turbo linear: same math, plus a call counter."""

    calls = 0

    def forward(self, x):
        FakeLinear.calls += 1
        return super().forward(x)


class FakeBackend:
    def __init__(self):
        self.checked = []

    def check(self, p):
        self.checked.append(p.linear)

    def _convert(self, tag):
        def convert(lin):
            lin.__class__ = FakeLinear
            lin.tag = tag

        return convert

    def fp8(self, p):
        return self._convert(f"{p.linear}:{p.fp8_granularity}:{p.fp8_format}")

    def band_fp8(self):
        return self._convert("band")

    def fp4(self, p):
        return self._convert(f"mxfp4:bwd={p.mxfp4_backward}")


def load(opts, **kw):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: dict(opts, **kw)})


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield
    FakeLinear.calls = 0


def linears(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}


def swapped(model):
    return {n for n, m in linears(model).items() if isinstance(m, FakeLinear)}


def run(model, opts):
    load(opts)
    return apply_precision(model, prec.Precision.from_options(), FakeBackend())


# ---------------------------------------------------------------- swap coverage per fixture
def test_wan_swap_respects_include_and_exclude():
    model = tm.tiny_wan()
    filters = model.quant_filters()
    expected = {n for n in linears(model) if filters.matches(n)}
    assert expected and expected != set(linears(model))  # the filter really selects a subset
    report = run(model, {"linear": "fp8"})
    assert swapped(model) == expected
    assert report.total == len(expected) and report.filtered == len(linears(model)) - len(expected)
    # excluded or outside-the-include linears are untouched plain nn.Linear
    for name, mod in linears(model).items():
        if name not in expected:
            assert type(mod) is nn.Linear and getattr(mod, MARK, None) is None
    assert not any(".norm" in n for n in swapped(model))


def test_qwen_image_swaps_only_the_block_linears():
    model = tm.tiny_qwen_image()
    expected = {n for n in linears(model) if model.quant_filters().matches(n)}
    report = run(model, {"linear": "fp8"})
    assert swapped(model) == expected and expected != set(linears(model))
    assert all(n.startswith("transformer_blocks.") and "_mod" not in n for n in expected)
    assert report.kept == 0


@pytest.mark.parametrize("make", [tm.tiny_wan, tm.tiny_qwen_image])
def test_misaligned_linears_are_kept(make):
    model = make()
    # the tiny dims (4, 16, 32, ...) are all below the 256 AITER needs for mxfp4: nothing is eligible,
    # which must be a skip and not an error
    model.capabilities = Capabilities(fp8=True, mx=True)
    report = run(model, {"linear": "mxfp4"})
    assert report.total == 0 and swapped(model) == set()
    # fp8 alignment is 16: the 4-wide patch embedding of Wan (4 channels) stays bf16
    model = make()
    report = run(model, {"linear": "fp8"})
    assert all(
        m.in_features % 16 == 0 and m.out_features % 16 == 0
        for n, m in linears(model).items()
        if n in swapped(model)
    )
    # the report counts candidates the hook's filters selected: the 24-wide text embedder / txt_in (outside them) is
    # misaligned too and simply not a candidate
    flt = model.quant_filters()
    assert report.kept == sum(
        1 for n, m in linears(model).items() if flt.matches(n) and (m.in_features % 16 or m.out_features % 16)
    )


def test_chooser_alignment_per_mode():
    lin = lambda i, o: nn.Linear(i, o)  # noqa: E731
    be = FakeBackend()
    for opts, ok, bad in [
        ({"linear": "fp8"}, (16, 32), (8, 32)),
        ({"linear": "mxfp8"}, (32, 64), (16, 64)),
        ({"linear": "mxfp4"}, (256, 512), (128, 256)),
        ({"linear": "mxfp4", "mxfp4_preshuffle": False}, (128, 256), (64, 128)),
    ]:
        load(opts)
        choose = make_chooser(prec.Precision.from_options(), be, [])
        assert choose("x", lin(*ok)) is not None, opts
        assert choose("x", lin(*bad)) is None, opts


def test_mxfp4_sensitive_band():
    names = [f"blocks.{i}.attn.to_q" for i in range(6)] + ["proj_out"]
    load(
        {
            "linear": "mxfp4",
            "mxfp4_sensitive_layers": True,
            "mxfp4_sensitive_start": 1,
            "mxfp4_sensitive_end": 2,
        }
    )
    choose = make_chooser(prec.Precision.from_options(), FakeBackend(), names)
    big = nn.Linear(256, 256)
    labels = {n: (choose(n, big) or (None,))[0] for n in names}
    assert labels == {
        "blocks.0.attn.to_q": "fp8_band",
        "blocks.1.attn.to_q": "mxfp4",
        "blocks.2.attn.to_q": "mxfp4",
        "blocks.3.attn.to_q": "mxfp4",
        "blocks.4.attn.to_q": "fp8_band",
        "blocks.5.attn.to_q": "fp8_band",
        "proj_out": "mxfp4",
    }
    load({"linear": "mxfp4", "mxfp4_sensitive_layers": True, "mxfp4_sensitive_precision": "bf16"})
    choose = make_chooser(prec.Precision.from_options(), FakeBackend(), names)
    assert choose("blocks.0.attn.to_q", big) is None  # band in bf16: kept as nn.Linear


def test_option_values_reach_the_backend():
    model = tm.tiny_wan()
    run(
        model,
        {
            "linear": "fp8",
            "fp8_granularity": "tensorwise",
            "fp8_format": "hybrid",
        },
    )
    assert {m.tag for m in linears(model).values() if isinstance(m, FakeLinear)} == {"fp8:tensorwise:hybrid"}
    model = tm.tiny_wan()
    model.capabilities = Capabilities(fp8=True, mx=True)
    load({"linear": "mxfp4", "mxfp4_backward": "bf16"})
    p = prec.Precision.from_options()
    assert p.mxfp4_backward == "bf16" and p.band is False and p.mxfp4_preshuffle is True


# ---------------------------------------------------------------- names and parameters unchanged
@pytest.mark.parametrize("make", [tm.tiny_wan, tm.tiny_qwen_image])
def test_params_and_state_dict_keys_unchanged(make):
    model = make()
    before_params = {n: p for n, p in model.named_parameters()}
    before_keys = list(model.state_dict())
    run(model, {"linear": "fp8"})
    assert swapped(model)
    after_params = dict(model.named_parameters())
    assert list(after_params) == list(before_params)
    assert all(after_params[n] is before_params[n] for n in before_params)  # same Parameter objects
    assert list(model.state_dict()) == before_keys


def test_forward_unchanged_with_a_transparent_swap():
    model = tm.tiny_wan()
    x, t, cond = tm.wan_batch()
    ref = model.predict(x, t, cond)
    run(model, {"linear": "fp8"})
    assert torch.equal(model.predict(x, t, cond), ref) and FakeLinear.calls > 0


def test_requires_grad_and_training_flag_survive():
    model = tm.tiny_wan()
    frozen = model.blocks[0].attn1.to_q
    frozen.weight.requires_grad_(False)
    model.eval()
    run(model, {"linear": "fp8"})
    assert isinstance(frozen, FakeLinear) and not frozen.weight.requires_grad and not frozen.training


def test_save_pretrained_roundtrip_keeps_diffusers_keys(tmp_path):
    model = tm.tiny_wan()
    stock_keys = set(WanTransformer3DModel(**tm.WAN_CONFIG).state_dict())
    run(model, {"linear": "fp8"})
    model.save_pretrained(tmp_path)
    from safetensors.torch import load_file

    saved = load_file(str(tmp_path / "diffusion_pytorch_model.safetensors"))
    assert set(saved) == stock_keys
    # loads in stock diffusers and back into the Primus class, with the same weights
    x, t, cond = tm.wan_batch()
    stock = WanTransformer3DModel.from_pretrained(tmp_path)
    back = tm.TinyWan.from_pretrained(tmp_path)
    ref = stock(
        hidden_states=x,
        timestep=t * 1000,
        encoder_hidden_states=cond["encoder_hidden_states"],
        return_dict=False,
    )[0]
    assert torch.allclose(back.predict(x, t, cond), ref, atol=1e-6)
    assert set(back.state_dict()) == stock_keys


# ---------------------------------------------------------------- idempotence
def test_apply_twice_is_a_no_op():
    model = tm.tiny_wan()
    first = run(model, {"linear": "fp8"})
    names = swapped(model)
    second = run(model, {"linear": "fp8"})
    assert second.total == 0 and second.already == first.total and swapped(model) == names
    # a different precision on top does not re-wrap either
    third = run(model, {"linear": "mxfp8"})
    assert third.total == 0 and {m.tag for m in linears(model).values() if isinstance(m, FakeLinear)} == {
        "fp8:tensorwise:e4m3"
    }


# ---------------------------------------------------------------- options and capabilities
def test_bf16_is_the_default_and_a_no_op():
    from primus.backends.diffusion.diffusers import options

    hook = QuantizationBuildHook(FakeBackend())
    assert not hook.applies(tm.tiny_wan(), None)
    options.load({SECTION: {"linear": "bf16"}})
    assert not hook.applies(tm.tiny_wan(), None)
    model = tm.tiny_wan()
    assert hook.apply(model, None) is model and swapped(model) == set()


def test_misspelled_option_fails_validate():
    from primus.backends.diffusion.diffusers import options

    load({"linaer": "fp8"})
    with pytest.raises(ValueError, match=f"{SECTION}.linaer"):
        options.validate()
    load({"linear": "fp8", "fp8_granularity": "tensorwise", "fp8_format": "hybrid"})
    options.validate()  # every real key is declared


@pytest.mark.parametrize(
    "opts",
    [
        {"linear": "fp9"},
        {"linear": "fp8", "fp8_granularity": "tensor"},
        {"linear": "fp8", "fp8_format": "e3m4"},
        {"linear": "mxfp4", "mxfp4_backward": "fp16"},
        {"linear": "mxfp4", "mxfp4_sensitive_precision": "fp4"},
        {"linear": "mxfp4", "mxfp4_sensitive_start": -1},
    ],
)
def test_invalid_values_fail(opts):
    load(opts)
    with pytest.raises(ValueError, match=SECTION):
        prec.Precision.from_options()


class NoCaps(PrimusDiffusionModel, WanTransformer3DModel):
    pass


def test_missing_capability_fails_clearly():
    with pytest.raises(ValueError, match=r"capabilities\.fp8"):
        run(NoCaps(**tm.WAN_CONFIG), {"linear": "fp8"})
    with pytest.raises(ValueError, match=r"capabilities\.mx"):
        run(NoCaps(**tm.WAN_CONFIG), {"linear": "mxfp8"})
    for mode in ("mxfp8", "mxfp4"):
        with pytest.raises(ValueError, match=r"capabilities\.mx"):
            run(tm.tiny_qwen_image(), {"linear": mode})  # TinyQwenImage: fp8 but not mx
    model = tm.tiny_wan()  # TinyWan: mx=True, so this one is allowed (nothing is aligned, nothing swapped)
    run(model, {"linear": "mxfp4"})


def test_a_model_that_declares_mxfp8_only_is_refused_for_mxfp4():
    """``mx`` with ``mx_formats=("mxfp8",)``: the MXFP8 recipe is accepted, an MXFP4 recipe names the format and what the
    model declares, and a recipe that mixes the two (``groups``) is refused as well."""
    model = tm.tiny_wan()
    model.capabilities = Capabilities(fp8=True, mx=True, mx_formats=("mxfp8",))
    run(model, {"linear": "mxfp8"})
    refusal = r"runs MX GEMMs in mxfp4, and capabilities\.mx_formats of \w+ declares mxfp8 only"
    with pytest.raises(ValueError, match=refusal):
        run(model, {"linear": "mxfp4"})
    with pytest.raises(ValueError, match=refusal):
        run(model, {"linear": "mxfp8", "groups": {"*blocks.0*": "mxfp4"}})
    model.capabilities = Capabilities(fp8=True, mx=True)  # declared without an allow-list: every MX format
    run(model, {"linear": "mxfp4"})


def test_an_mxfp4_recipe_with_an_fp8_backward_needs_the_fp8_capability():
    """``mxfp4_backward: fp8`` runs tensorwise FP8 backward GEMMs, so a model that declares ``mx`` without ``fp8`` is
    refused for it, as for the FP8 band and the FP8 switch; the default MXFP4 backward needs only ``mx``."""
    model = tm.tiny_wan()
    model.capabilities = Capabilities(mx=True)
    run(model, {"linear": "mxfp4"})  # MXFP4 backward: mx is enough
    refusal = r"needs capabilities\.fp8=True, which \w+ does not declare"
    with pytest.raises(ValueError, match=refusal):
        run(model, {"linear": "mxfp4", "mxfp4_backward": "fp8"})
    with pytest.raises(ValueError, match=refusal):
        run(model, {"linear": "mxfp8", "groups": {"*blocks.0*": "mxfp4"}, "mxfp4_backward": "fp8"})
    run(model, {"linear": "mxfp8", "mxfp4_backward": "fp8"})  # no MXFP4 linear: the key is not read
    model.capabilities = Capabilities(fp8=True, mx=True)
    run(model, {"linear": "mxfp4", "mxfp4_backward": "fp8"})


def test_backend_check_runs_before_the_walk():
    class Refusing(FakeBackend):
        def check(self, p):
            raise RuntimeError("no gfx950")

    load({"linear": "fp8"})
    model = tm.tiny_wan()
    with pytest.raises(RuntimeError, match="no gfx950"):
        apply_precision(model, prec.Precision.from_options(), Refusing())
    assert swapped(model) == set()


# ---------------------------------------------------------------- registration and LoRA ordering
def test_hook_is_registered_at_order_200_by_components():
    components.load_all()
    hooks = {h.name: h for h in extension_points.model_build_hooks}
    assert hooks["quantization"].order == QUANTIZATION_HOOK_ORDER == 200
    orders = [h.order for h in extension_points.model_build_hooks]
    assert orders == sorted(orders)
    n = sum(1 for h in extension_points.model_build_hooks if h.name == "quantization")
    components.load_all()
    assert sum(1 for h in extension_points.model_build_hooks if h.name == "quantization") == n == 1


def test_lora_wraps_swapped_linears_and_trains():
    pytest.importorskip("peft")
    from primus.backends.diffusion.diffusers.engine import (
        DiffusersEngine,
        EngineConfig,
        LoraConfig,
    )

    ext = ExtensionPoints()
    ext.add_model_build_hook(QuantizationBuildHook(FakeBackend()))
    load({"linear": "fp8"})
    eng = DiffusersEngine(tm.tiny_wan(), EngineConfig(lr=1e-2, lora=LoraConfig(rank=2)), extension_points=ext)
    eng.initialize()
    wrapped = [m for n, m in eng.module.named_modules() if hasattr(m, "base_layer") and "to_q" in n]
    assert wrapped and all(
        isinstance(m.base_layer, FakeLinear) for m in wrapped
    )  # LoRA sits on the swapped linear
    x, t, cond = tm.wan_batch()
    FakeLinear.calls = 0
    out = eng.module(
        hidden_states=x,
        timestep=t * 1000,
        encoder_hidden_states=cond["encoder_hidden_states"],
        return_dict=False,
    )[0]
    out.square().mean().backward()
    assert FakeLinear.calls > 0
    lora_grads = [p.grad for n, p in eng.module.named_parameters() if "lora_B" in n]
    assert lora_grads and all(g is not None and g.abs().sum() > 0 for g in lora_grads)


def test_full_weight_training_step_through_the_engine():
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    ext = ExtensionPoints()
    ext.add_model_build_hook(QuantizationBuildHook(FakeBackend()))
    load({"linear": "fp8"})
    model = tm.tiny_wan()
    keys = list(model.state_dict())
    eng = DiffusersEngine(model, EngineConfig(lr=1e-2), extension_points=ext)
    eng.initialize()
    assert swapped(eng.module) and list(eng.module.state_dict()) == keys
    # the optimizer holds the very Parameter objects of the swapped modules
    opt_ids = {id(p) for g in eng.optimizer.param_groups for p in g["params"]}
    assert id(eng.module.blocks[0].attn1.to_q.weight) in opt_ids


@pytest.mark.parametrize("granularity", ["rowwise", "blockwise"])
def test_unsupported_fp8_granularities_are_refused(granularity):
    load({"linear": "fp8", "fp8_granularity": granularity})
    with pytest.raises(ValueError, match=f"fp8_granularity={granularity} is not supported"):
        prec.Precision.from_options()


@pytest.mark.parametrize("key,value", [("fp8_rowwise_experimental", True), ("fp8_block_size", 64)])
def test_options_that_never_shipped_are_plain_unknown_keys(key, value):
    from primus.backends.diffusion.diffusers import options

    load({"linear": "fp8", key: value})
    with pytest.raises(ValueError, match=rf"unknown primus_diffusion option.*{key}"):
        options.validate()


@pytest.mark.parametrize("fmt", ["e5m2", "hybrid"])
def test_mxfp8_takes_e4m3_only(fmt):
    load({"linear": "mxfp8", "fp8_format": fmt})
    with pytest.raises(ValueError, match="fp8_format=.* is not supported with mxfp8"):
        prec.Precision.from_options()
    # a mxfp8 group counts too, where the default linear is fp8
    load({"linear": "fp8", "fp8_format": fmt, "groups": {"attn": "mxfp8"}})
    with pytest.raises(ValueError, match="fp8_format=.* is not supported with mxfp8"):
        prec.Precision.from_options()
    # the tensorwise fp8 path keeps all three, and mxfp8 keeps its default
    load({"linear": "fp8", "fp8_format": fmt})
    assert prec.Precision.from_options().fp8_format == fmt
    load({"linear": "mxfp8"})
    assert prec.Precision.from_options().fp8_format == "e4m3"


def test_precision_state_records_every_option_that_changes_a_linear(caplog):
    import logging

    from primus.backends.diffusion.diffusers.quantization import register

    provider = register.PrecisionStateProvider()
    band = {
        "linear": "mxfp4",
        "mxfp4_gradient_sr": True,
        "mxfp4_preshuffle": False,
        "mxfp4_sensitive_layers": True,
        "mxfp4_sensitive_start": 1,
        "mxfp4_sensitive_end": 3,
        "mxfp4_sensitive_precision": "bf16",
    }
    load(band)
    saved = provider.state_dict()
    for key, value in band.items():
        assert saved[key] == value, key
    # a resume with the band, rounding and layout changed warns for each of them
    load({"linear": "mxfp4"})
    with caplog.at_level(logging.WARNING, logger=register._LOG.name):
        provider.load_state_dict(dict(saved))
    warned = next(r.getMessage() for r in caplog.records if "different precision" in r.getMessage())
    for key in set(band) - {"linear"}:
        assert key in warned, key
    # an older checkpoint without those keys loads quietly (only the saved keys are compared)
    caplog.clear()
    old = {k: v for k, v in saved.items() if k in ("linear", "fp8_format", "mxfp4_backward")}
    with caplog.at_level(logging.WARNING, logger=register._LOG.name):
        provider.load_state_dict(old)
    assert not [r for r in caplog.records if "different precision" in r.getMessage()]


def test_a_key_that_no_linear_reads_warns_once(caplog, monkeypatch):
    """Setting a key whose mode is not active is accepted and does nothing: one warning names it."""
    import logging

    monkeypatch.setattr(prec, "_warned_inert", set(), raising=False)  # the once-per-process memory
    inert = [
        ({"linear": "mxfp8", "mxfp4_sensitive_layers": True}, "mxfp4_sensitive_layers"),
        ({"linear": "mxfp4", "mxfp4_backward": "fp8", "mxfp4_gradient_sr": True}, "mxfp4_gradient_sr"),
        ({"linear": "mxfp4", "fp8_format": "hybrid"}, "fp8_format"),
        (
            {"linear": "fp8", "mxfp4_sensitive_layers": True, "mxfp4_sensitive_start": 1},
            "mxfp4_sensitive_start",
        ),
    ]
    for opts, key in inert:
        load(opts)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=prec.__name__):
            prec.Precision.from_options()
            prec.Precision.from_options()  # the same recipe again: the warning is not repeated
        warned = [r.getMessage() for r in caplog.records if "has no effect" in r.getMessage()]
        assert len(warned) == 1 and key in warned[0], (opts, warned)
    # the reason is true of the recipe: an MXFP4 recipe's sensitive band and FP8 backward do run FP8, in a fixed recipe
    for opts, reason in [
        ({"linear": "mxfp4", "fp8_format": "hybrid"}, "no linear runs fp8 or mxfp8"),
        (
            {"linear": "mxfp4", "fp8_format": "hybrid", "mxfp4_sensitive_layers": True},
            "the FP8 of the sensitive band is tensorwise hybrid",
        ),
        (
            {"linear": "mxfp4", "fp8_format": "hybrid", "mxfp4_backward": "fp8"},
            "the FP8 of the fp8 backward is tensorwise hybrid",
        ),
        (
            {
                "linear": "mxfp4",
                "fp8_format": "hybrid",
                "mxfp4_backward": "fp8",
                "mxfp4_sensitive_layers": True,
            },
            "the FP8 of the sensitive band and the fp8 backward is tensorwise hybrid",
        ),
        (  # no MXFP4 linear: the fp8 backward does not run, so the reason does not name it
            {"linear": "mxfp6", "fp8_format": "hybrid", "mxfp4_backward": "fp8"},
            "no linear runs fp8 or mxfp8",
        ),
        (  # an MXFP4 group next to the MXFP6 linears: the fp8 backward runs
            {
                "linear": "mxfp6",
                "groups": {"attn": "mxfp4"},
                "fp8_format": "hybrid",
                "mxfp4_backward": "fp8",
            },
            "the FP8 of the fp8 backward is tensorwise hybrid",
        ),
        (  # a bf16 band runs no FP8
            {
                "linear": "mxfp4",
                "fp8_format": "hybrid",
                "mxfp4_sensitive_layers": True,
                "mxfp4_sensitive_precision": "bf16",
            },
            "no linear runs fp8 or mxfp8",
        ),
    ]:
        load(opts)
        assert dict(prec.Precision.from_options().inert_settings())["fp8_format"] == (
            reason if reason.startswith("no linear") else f"no fp8 or mxfp8 linear; {reason}, not this format"
        ), opts
    # keys that are read, defaults written out, and a recipe that is off say nothing
    quiet = [
        {
            "linear": "mxfp4",
            "mxfp4_gradient_sr": True,
            "mxfp4_sensitive_layers": True,
            "mxfp4_sensitive_start": 1,
        },
        {"linear": "mxfp4", "mxfp4_backward": "fp8", "mxfp4_gradient_sr": False},
        {"linear": "fp8", "fp8_format": "hybrid"},
        {"linear": "mxfp8", "fp8_format": "e4m3", "mxfp4_preshuffle": True},
        {"linear": "fp8", "groups": {"attn": "mxfp4"}, "mxfp4_sensitive_layers": True},
        {"linear": "bf16", "fp8_format": "hybrid", "mxfp4_sensitive_layers": True},
    ]
    for opts in quiet:
        load(opts)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=prec.__name__):
            prec.Precision.from_options()
        assert not [r for r in caplog.records if "has no effect" in r.getMessage()], opts


def test_model_with_default_quant_filters_is_refused():
    class Plain(PrimusDiffusionModel, WanTransformer3DModel):
        capabilities = Capabilities(fp8=True)

    with pytest.raises(ValueError, match="does not override quant_filters"):
        run(Plain(**tm.WAN_CONFIG), {"linear": "fp8"})


def test_linear_subclass_with_its_own_forward_is_not_swapped():
    class Special(nn.Linear):
        def forward(self, x):
            return super().forward(x) * 2

    model = tm.tiny_wan()
    name = next(n for n in linears(model) if model.quant_filters().matches(n))
    parent = model.get_submodule(name.rsplit(".", 1)[0])
    lin = model.get_submodule(name)
    special = Special(lin.in_features, lin.out_features)
    setattr(parent, name.rsplit(".", 1)[1], special)
    run(model, {"linear": "fp8"})
    assert type(model.get_submodule(name)) is Special and getattr(special, MARK, None) is None
