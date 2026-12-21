###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_precision.mxfp8_backward``: option rules, the config built for Turbo, and the capability check.

Primus-Turbo is replaced by a fake ``primus_turbo`` package whose ``Float8QuantConfig`` has the backward-format
fields or not. Nothing here computes a GEMM: the key only has to produce the right ``Float8QuantConfig`` for
Turbo's public ``gemm_fp8``.
"""

import dataclasses
import enum
import sys
import types
from typing import Optional

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers.interface import (  # noqa: E402
    Capabilities,
    PrimusDiffusionModel,
    QuantFilters,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    register,
    turbo,
)
from primus.backends.diffusion.diffusers.quantization.hook import (  # noqa: E402
    apply_precision,
)

SECTION = "primus_diffusion_precision"


class Format(enum.Enum):
    E4M3 = "e4m3"
    E5M2 = "e5m2"
    HYBRID = "hybrid"
    E2M1_X2 = "e2m1_x2"


class ScalingGranularity(enum.Enum):
    TENSORWISE = "tensorwise"
    MX_BLOCKWISE = "mx_blockwise"


class ScaleDtype(enum.Enum):
    E8M0 = "e8m0"


@dataclasses.dataclass
class Float4QuantConfig:
    use_gradient_sr: bool = False
    use_preshuffle: bool = False


def _float8_cls(with_backward_fields: bool):
    fields = [
        ("format", Format, Format.E4M3),
        ("granularity", ScalingGranularity, ScalingGranularity.TENSORWISE),
        ("block_size", Optional[int], None),
        ("scale_dtype", Optional[ScaleDtype], None),
    ]
    if with_backward_fields:
        fields += [
            ("dgrad_format", Optional[Format], None),
            ("wgrad_format", Optional[Format], None),
            ("fp4_backward", Optional[Float4QuantConfig], None),
        ]
    return dataclasses.make_dataclass(
        "Float8QuantConfig", [(n, t, dataclasses.field(default=d)) for n, t, d in fields]
    )


def install_fake_turbo(monkeypatch, with_backward_fields=True, with_e2m1=True, version="0.0.fake"):
    fmt = Format
    if not with_e2m1:
        fmt = enum.Enum("Format", {m.name: m.value for m in Format if m is not Format.E2M1_X2})
    lp = types.ModuleType("primus_turbo.pytorch.core.low_precision")
    lp.Float8QuantConfig = _float8_cls(with_backward_fields)
    lp.Float4QuantConfig = Float4QuantConfig
    lp.Format, lp.ScalingGranularity, lp.ScaleDtype = fmt, ScalingGranularity, ScaleDtype
    lp.MXFP8_BLOCK_SIZE = 32
    lp.check_mxfp8_support = lambda: (True, "")
    lp.check_fp8_support = lambda: (True, "")
    lp.check_mxfp4_support = lambda: (True, "")
    root = types.ModuleType("primus_turbo")
    root.__version__ = version
    pytorch, core = types.ModuleType("primus_turbo.pytorch"), types.ModuleType("primus_turbo.pytorch.core")
    root.pytorch, pytorch.core, core.low_precision = pytorch, core, lp
    for name, mod in (
        ("primus_turbo", root),
        ("primus_turbo.pytorch", pytorch),
        ("primus_turbo.pytorch.core", core),
        ("primus_turbo.pytorch.core.low_precision", lp),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return lp


def load(**opts):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: opts})


def precision(**opts):
    load(**opts)
    return prec.Precision.from_options()


# ---------------------------------------------------------------- option rules
def test_default_is_mxfp8_and_equal_to_the_absent_key(fresh_options):
    assert precision(linear="mxfp8").mxfp8_backward == "mxfp8"
    assert precision(linear="mxfp8", mxfp8_backward="mxfp8") == precision(linear="mxfp8")


def test_mxfp4_is_accepted_for_mxfp8_linears_and_groups(fresh_options):
    assert precision(linear="mxfp8", mxfp8_backward="mxfp4").mxfp8_backward == "mxfp4"
    p = precision(linear="mxfp4", groups={"text": "mxfp8"}, mxfp8_backward="mxfp4")
    assert p.mxfp8_backward == "mxfp4"


@pytest.mark.parametrize("value", ["fp8", "bf16", "fp4", "MXFP6"])
def test_other_values_are_not_offered(fresh_options, value):
    load(linear="mxfp8", mxfp8_backward=value)
    with pytest.raises(ValueError, match=f"{SECTION}.mxfp8_backward"):
        prec.Precision.from_options()


@pytest.mark.parametrize(
    "opts, match",
    [
        ({"linear": "bf16"}, "no linear runs mxfp8"),
        ({"linear": "mxfp4"}, "no linear runs mxfp8"),
        ({"linear": "fp8"}, "no linear runs mxfp8"),
        ({"linear": "fp8", "groups": {"text": "mxfp8"}}, "tensorwise fp8"),
        ({"linear": "mxfp8", "groups": {"single": "fp8"}}, "tensorwise fp8"),
        ({"linear": "mxfp8", "fp8_format": "hybrid"}, "fp8_format=hybrid"),
    ],
)
def test_refusals(fresh_options, opts, match):
    load(mxfp8_backward="mxfp4", **opts)
    with pytest.raises(ValueError, match=match):
        prec.Precision.from_options()


def test_explicit_default_without_an_mxfp8_linear_is_not_refused(fresh_options):
    assert precision(linear="fp8", mxfp8_backward="mxfp8").mxfp8_backward == "mxfp8"


def test_key_is_declared_so_a_typo_still_fails(fresh_options):
    from primus.backends.diffusion.diffusers import options

    load(linear="mxfp8", mxfp8_backward="mxfp4")
    options.validate()
    load(linear="mxfp8", mxfp8_backwrd="mxfp4")
    with pytest.raises(ValueError, match="mxfp8_backwrd"):
        options.validate()


def test_checkpoint_provider_records_the_key(fresh_options):
    load(linear="mxfp8", mxfp8_backward="mxfp4")
    assert register.PrecisionStateProvider().state_dict()["mxfp8_backward"] == "mxfp4"
    load(linear="mxfp8")
    assert register.PrecisionStateProvider().state_dict()["mxfp8_backward"] == "mxfp8"


def test_resume_from_a_checkpoint_without_the_key(fresh_options, caplog):
    import logging

    prov = register.PrecisionStateProvider()
    load(linear="mxfp8")
    old = prov.state_dict()
    old.pop("mxfp8_backward")  # saved before the key existed
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(dict(old))
    assert "different precision" not in caplog.text  # the default backward is what it ran
    load(linear="mxfp8", mxfp8_backward="mxfp4")
    with caplog.at_level(logging.WARNING):
        prov.load_state_dict(dict(old))
    assert "different precision" in caplog.text and "mxfp8_backward" in caplog.text


def test_default_alignment_stays_mxfp8s(fresh_options):
    assert precision(linear="mxfp8").feature_multiple() == prec.MXFP8_ALIGN == 32
    assert precision(linear="mxfp8", mxfp8_backward="mxfp8").feature_multiple() == 32


@pytest.mark.parametrize("preshuffle, expected", [(True, 256), (False, 128)])
def test_mxfp4_backward_alignment_is_the_mxfp4_one(fresh_options, preshuffle, expected):
    p = precision(linear="mxfp8", mxfp8_backward="mxfp4", mxfp4_preshuffle=preshuffle)
    assert p.feature_multiple() == expected
    assert p.feature_multiple() == precision(linear="mxfp4", mxfp4_preshuffle=preshuffle).feature_multiple()
    assert expected == (prec.AITER_K_MULTIPLE if preshuffle else prec.FP4_ALIGN)


def test_capabilities_are_those_of_mxfp8(fresh_options):
    p = precision(linear="mxfp8", mxfp8_backward="mxfp4")
    assert p.capability_requests() == precision(linear="mxfp8").capability_requests()


# ---------------------------------------------------------------- the config handed to Turbo
def test_default_config_is_todays_and_passes_no_new_kwargs(fresh_options, monkeypatch):
    # a Turbo without the backward fields: the default path must still build (it must not name them)
    lp = install_fake_turbo(monkeypatch, with_backward_fields=False)
    cfg = turbo.fp8_config(precision(linear="mxfp8"))
    assert cfg == lp.Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
    )
    assert turbo.fp8_config(precision(linear="mxfp8", mxfp8_backward="mxfp8")) == cfg


def test_default_config_equals_todays_with_the_new_fields_present(fresh_options, monkeypatch):
    lp = install_fake_turbo(monkeypatch)
    cfg = turbo.fp8_config(precision(linear="mxfp8"))
    assert cfg == lp.Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
    )
    assert cfg.dgrad_format is None and cfg.wgrad_format is None and cfg.fp4_backward is None


@pytest.mark.parametrize("sr", [False, True])
@pytest.mark.parametrize("preshuffle", [False, True])
def test_mxfp4_config(fresh_options, monkeypatch, sr, preshuffle):
    lp = install_fake_turbo(monkeypatch)
    p = precision(
        linear="mxfp8",
        mxfp8_backward="mxfp4",
        fp8_format="e5m2",
        mxfp4_gradient_sr=sr,
        mxfp4_preshuffle=preshuffle,
    )
    assert turbo.fp8_config(p) == lp.Float8QuantConfig(
        format=Format.E5M2,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        dgrad_format=Format.E2M1_X2,
        wgrad_format=Format.E2M1_X2,
        fp4_backward=Float4QuantConfig(use_gradient_sr=sr, use_preshuffle=preshuffle),
    )


def test_converter_hands_the_config_to_the_float8_linear_unchanged(fresh_options, monkeypatch):
    import torch.nn as nn

    lp = install_fake_turbo(monkeypatch)
    p = precision(linear="mxfp8", mxfp8_backward="mxfp4")
    lin = nn.Linear(256, 256)
    turbo.TurboBackend().fp8(p)(lin)
    assert type(lin) is turbo.Float8Linear
    assert lin.config == lp.Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        dgrad_format=Format.E2M1_X2,
        wgrad_format=Format.E2M1_X2,
        fp4_backward=Float4QuantConfig(use_gradient_sr=False, use_preshuffle=True),
    )
    assert lin.token_align == 256


def test_token_align_is_32_by_default_and_256_with_the_fp4_backward(fresh_options, monkeypatch):
    import torch.nn as nn

    install_fake_turbo(monkeypatch)
    for opts, aligned in (
        ({}, 32),
        ({"mxfp8_backward": "mxfp4"}, 256),
        ({"mxfp8_backward": "mxfp4", "mxfp4_preshuffle": False}, 256),
    ):
        lin = nn.Linear(256, 256)
        turbo.TurboBackend().fp8(precision(linear="mxfp8", **opts))(lin)
        assert lin.token_align == aligned, opts


# ---------------------------------------------------------------- capability check
def test_check_passes_with_backward_formats(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch)
    turbo.TurboBackend().check(precision(linear="mxfp8", mxfp8_backward="mxfp4"))


@pytest.mark.parametrize(
    "kw, missing",
    [
        (dict(with_backward_fields=False), "Float8QuantConfig.dgrad_format"),
        (dict(with_backward_fields=False), "Float8QuantConfig.fp4_backward"),
        (dict(with_e2m1=False), "Format.E2M1_X2"),
    ],
)
def test_check_refuses_naming_key_and_version(fresh_options, monkeypatch, kw, missing):
    install_fake_turbo(monkeypatch, version="9.9.9.dev1", **kw)
    with pytest.raises(RuntimeError) as exc:
        turbo.TurboBackend().check(precision(linear="mxfp8", mxfp8_backward="mxfp4"))
    msg = str(exc.value)
    assert f"{SECTION}.mxfp8_backward=mxfp4" in msg and "9.9.9.dev1" in msg and missing in msg


def test_check_does_not_look_without_the_key(fresh_options, monkeypatch):
    install_fake_turbo(monkeypatch, with_backward_fields=False, with_e2m1=False)
    turbo.TurboBackend().check(precision(linear="mxfp8"))
    turbo.TurboBackend().check(precision(linear="mxfp4", mxfp4_preshuffle=True))


def test_check_also_probes_mxfp4_support(fresh_options, monkeypatch):
    lp = install_fake_turbo(monkeypatch)
    lp.check_mxfp4_support = lambda: (False, "no fp4 on this GPU")
    with pytest.raises(RuntimeError, match=r"mxfp8_backward=mxfp4: no fp4 on this GPU"):
        turbo.TurboBackend().check(precision(linear="mxfp8", mxfp8_backward="mxfp4"))
    turbo.TurboBackend().check(precision(linear="mxfp8"))  # the default path does not ask


class _Model(PrimusDiffusionModel, nn.Module):
    """Minimal model for ``apply_precision``: two groups of linears, mx capability."""

    capabilities = Capabilities(mx=True)

    def quant_filters(self):  # an override, so the hook accepts the model
        return QuantFilters()

    def __init__(self, shapes):
        super().__init__()
        self.text = nn.ModuleDict({f"l{i}": nn.Linear(*s) for i, s in enumerate(shapes)})
        self.image = nn.ModuleDict({f"l{i}": nn.Linear(*s) for i, s in enumerate(shapes)})

    def precision_groups(self):
        return {"text": ["text.*"]}


class _RecordingBackend:
    def __init__(self):
        self.checked = []

    def check(self, p):
        self.checked.append((p.linear, p.mxfp8_backward))

    def fp8(self, p):
        return lambda lin: setattr(lin, "tag", p.linear)

    def fp4(self, p):
        return lambda lin: setattr(lin, "tag", "mxfp4")

    def band_fp8(self):
        return lambda lin: setattr(lin, "tag", "band")


def test_group_mode_check_covers_the_mxfp8_mode(fresh_options):
    # linear: mxfp4 with an mxfp8 group: the real apply_precision must check the mxfp8 mode with the key
    backend = _RecordingBackend()
    p = precision(linear="mxfp4", groups={"text": "mxfp8"}, mxfp8_backward="mxfp4")
    apply_precision(_Model([(256, 256)]), p, backend)
    assert sorted(backend.checked) == [("mxfp4", "mxfp4"), ("mxfp8", "mxfp4")]


# ---------------------------------------------------------------- chooser: alignment of the FP4 backward
def _chooser(backend_p):
    from primus.backends.diffusion.diffusers.quantization.hook import make_chooser

    return make_chooser(backend_p, _RecordingBackend(), [])


@pytest.mark.parametrize("preshuffle, ok_features", [(True, 256), (False, 128)])
def test_chooser_refuses_32_aligned_features_with_the_fp4_backward(fresh_options, preshuffle, ok_features):
    bad = [(ok_features, ok_features + 32), (ok_features + 32, ok_features)]  # 32-aligned, not 128/256
    choose = _chooser(precision(linear="mxfp8", mxfp8_backward="mxfp4", mxfp4_preshuffle=preshuffle))
    for i, o in bad:
        assert choose("x", nn.Linear(i, o)) is None, (i, o)
    assert choose("x", nn.Linear(ok_features, 2 * ok_features))[0] == "mxfp8"
    default = _chooser(precision(linear="mxfp8"))
    for i, o in bad:
        assert default("x", nn.Linear(i, o))[0] == "mxfp8", (i, o)


def test_chooser_keeps_256x288_in_bf16_with_the_fp4_backward(fresh_options):
    choose = _chooser(precision(linear="mxfp8", mxfp8_backward="mxfp4"))
    assert choose("x", nn.Linear(256, 288)) is None and choose("x", nn.Linear(288, 256)) is None
    default = _chooser(precision(linear="mxfp8"))
    assert default("x", nn.Linear(256, 288)) and default("x", nn.Linear(288, 256))


def test_group_chooser_mxfp8_group_uses_the_mxfp4_alignment(fresh_options):
    # text: mxfp8 with the FP4 backward; the rest: mxfp4. Both follow the mxfp4 rule: 256 with preshuffle, 128 without
    backend = _RecordingBackend()
    p = precision(linear="mxfp4", groups={"text": "mxfp8"}, mxfp8_backward="mxfp4", mxfp4_preshuffle=True)
    model = _Model([(256, 288), (256, 256)])
    report = apply_precision(model, p, backend)
    assert sorted(report.converted["mxfp8"]) == ["text.l1"]  # text.l0 (256x288) is not 256-aligned: kept
    assert "text.l0" not in sum(report.converted.values(), [])
    assert report.converted["mxfp4"] == ["image.l1"]  # image.l0 not 256-aligned either
    p128 = precision(linear="mxfp4", groups={"text": "mxfp8"}, mxfp8_backward="mxfp4", mxfp4_preshuffle=False)
    model = _Model([(128, 256), (288, 256)])
    report = apply_precision(model, p128, backend)
    assert sorted(report.converted["mxfp8"]) == ["text.l0"] and report.converted["mxfp4"] == ["image.l0"]


def test_no_impl_or_kernel_import_in_the_backend_sources():
    """AST check: turbo.py imports no impl, FlyDSL, aiter or Turbo kernel module and defines no custom op."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(turbo))
    banned = ("_impl", "flydsl", "aiter", "primus_turbo.kernels")
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            assert not any(b in name for b in banned), name
        if isinstance(node, ast.Attribute) and node.attr == "custom_op":
            raise AssertionError("custom_op in turbo.py")
        if isinstance(node, ast.ClassDef) and node.name != "_Fp4HighPrecisionBackward":
            for base in node.bases:
                assert "Function" not in ast.unparse(base), node.name  # no new autograd.Function
