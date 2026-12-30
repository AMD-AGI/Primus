###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the MX linear: an MXFP8 forward and an MXFP4 backward through Primus-Turbo's ``gemm_fp8``.

WHAT THESE ARE DEFENDING:
  The layer is a thin wrapper that selects a configuration of Primus-Turbo's public ``gemm_fp8`` and adds the
  bias, so what can go wrong is the selection: a setting that maps onto the wrong configuration field, a
  scale-rounding mode that is dropped, a layer that converts when it should not, or a swap that installs
  against a Primus-Turbo without the MXFP4 backward. Three kinds of test pin it.

  Byte-for-byte tests compare the layer with direct ``gemm_fp8`` calls that use the same configuration, built
  independently in the test, for the output and both gradients, at aligned and unaligned token counts, eager
  and compiled. They need a GPU where Primus-Turbo reports MXFP8 and MXFP4 support.

  A comparison with an FP32 truth catches a quantizer that loses part of its input, which the byte-for-byte
  tests cannot see because both sides would share the loss.

  The rest need no GPU. The settings, the conversion rule and the selector run without torch. A routing test
  runs the layer against stand-ins for Primus-Turbo and checks the call and its configuration, and a support
  test checks that a Primus-Turbo without the MXFP4 backward is refused at swap time, so the wiring is
  checked on machines that skip the GPU cases.

The GPU cases that change Primus-Turbo's cached settings restore them afterwards, whether or not the test
passes: Primus-Turbo reads its environment settings once and caches them, and CI runs every test module of a
worker in one process.
"""

import contextlib
import enum
import json
import os
import subprocess
import sys
import types
from collections import OrderedDict

import pytest

from primus.backends.automodel import options
from primus.backends.automodel.quantization import (
    _common,
    _fp4_common,
    _mx_common,
    fp8_linear,
    te_mxfp4_linear,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="needs torch")

MX_KEYS = (
    "mx_linear",
    "mx_forward",
    "mx_backward",
    "mx_scale_rounding_mode",
    "mx_gemm_backend",
    "mx_keep_bf16",
)


def _mx_gpu() -> bool:
    """MXFP8 and MXFP4 run on gfx950 and newer, and the layer needs Primus-Turbo's ``gemm_fp8``."""
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        import primus_turbo.pytorch.ops  # noqa: F401

        from primus.backends.automodel.quantization import _mx_common

        _mx_common.require_turbo()
        arch = torch.cuda.get_device_properties(0).gcnArchName
    except Exception:  # noqa: BLE001  (RuntimeError: Primus-Turbo without #800 and #826)
        return False
    return arch.startswith("gfx95")


requires_mx_gpu = pytest.mark.skipif(
    not _mx_gpu(), reason="needs a gfx950 GPU and a Primus-Turbo with gemm_fp8 (PRs #800 and #826)"
)


def _install_automodel_predicate(monkeypatch, predicate=lambda name, linear: True):
    """Stand in for AutoModel's FP8-safety predicate, which the conversion rule defers to."""
    pipeline = types.ModuleType("nemo_automodel._diffusers.auto_diffusion_pipeline")
    pipeline._is_fp8_training_safe_linear = predicate
    for name in ("nemo_automodel", "nemo_automodel._diffusers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, pipeline.__name__, pipeline)


def _linear(shape):
    return types.SimpleNamespace(weight=types.SimpleNamespace(shape=shape))


class TestSettings:
    """Every value outside the allowed list raises, naming the key, the value and the allowed values."""

    def test_defaults(self):
        assert _mx_common.is_enabled() is False
        assert _mx_common.resolve_settings() == _mx_common.MXSettings(
            forward="mxfp8",
            backward="mxfp4",
            scale_rounding_mode=1,
            gemm_backend="flydsl",
            keep_bf16=("condition_embedder.",),
        )

    @pytest.mark.parametrize(
        "key,value,allowed",
        [
            ("mx_forward", "mxfp6", "mxfp8"),
            ("mx_forward", "fp8", "mxfp8"),
            ("mx_backward", "fp4", "mxfp4"),
            ("mx_backward", "mxfp6", "mxfp4"),
            ("mx_gemm_backend", "aiter", "flydsl"),
            ("mx_gemm_backend", "hipblaslt", "flydsl"),
            ("mx_scale_rounding_mode", 3, "0, 1, 2"),
            ("mx_scale_rounding_mode", -1, "0, 1, 2"),
            ("mx_scale_rounding_mode", "x", "0, 1, 2"),
            ("mx_scale_rounding_mode", "1.5", "0, 1, 2"),
            ("mx_scale_rounding_mode", True, "0, 1, 2"),
        ],
    )
    def test_a_value_outside_the_allowed_list_raises(self, set_option, key, value, allowed):
        set_option(f"primus_turbo.{key}", value)
        with pytest.raises(ValueError) as error:
            _mx_common.resolve_settings()
        message = str(error.value)
        assert f"primus_turbo.{key}=" in message
        assert repr(value) in message
        assert f"expected one of {allowed}" in message

    @pytest.mark.parametrize("value", [5, [1], [""], ["blocks.", " "], {"blocks.": 1}])
    def test_a_malformed_keep_list_raises(self, set_option, value):
        set_option("primus_turbo.mx_keep_bf16", value)
        with pytest.raises(ValueError, match="primus_turbo.mx_keep_bf16=.*expected a list"):
            _mx_common.resolve_settings()

    def test_a_combination_outside_the_supported_ones_raises(self, set_option, monkeypatch):
        """Each value is checked against its own list first, so the combination check is only reachable
        once a list grows. Grow one here, as a later forward format would."""
        monkeypatch.setattr(_mx_common, "FORWARD_FORMATS", ("mxfp8", "mxfp6"))
        set_option("primus_turbo.mx_forward", "mxfp6")
        with pytest.raises(ValueError, match="not a supported combination"):
            _mx_common.resolve_settings()

    def test_values_are_case_insensitive_and_modes_may_be_strings(self, set_option):
        set_option("primus_turbo.mx_forward", "MXFP8")
        set_option("primus_turbo.mx_scale_rounding_mode", "2")
        settings = _mx_common.resolve_settings()
        assert (settings.forward, settings.scale_rounding_mode) == ("mxfp8", 2)

    @pytest.mark.parametrize(
        "value,expected",
        [
            (["blocks.0.", "blocks.1."], ("blocks.0.", "blocks.1.")),
            ("blocks.0., blocks.1.", ("blocks.0.", "blocks.1.")),
            ([], ()),
            ("", ("condition_embedder.",)),
            (None, ("condition_embedder.",)),
        ],
    )
    def test_the_keep_list_comes_from_a_list_or_a_string(self, set_option, value, expected):
        set_option("primus_turbo.mx_keep_bf16", value)
        assert _mx_common.resolve_settings().keep_bf16 == expected

    @requires_torch
    @pytest.mark.parametrize(
        "key,value", [("mx_forward", "mxfp6"), ("mx_scale_rounding_mode", 7), ("mx_gemm_backend", "aiter")]
    )
    def test_the_swap_raises_before_it_touches_primus_turbo(self, set_option, key, value):
        """The settings are checked by the swap, not by the patch: a patch that fails leaves the run training
        in bf16, and the swap runs while the model is built, where an exception stops the run."""
        from primus.backends.automodel.quantization import mx_linear

        set_option(f"primus_turbo.{key}", value)
        model = torch.nn.Sequential(torch.nn.Linear(256, 256))
        with pytest.raises(ValueError, match=f"primus_turbo.{key}="):
            mx_linear.replace_linears(model, "m")
        assert type(model[0]) is torch.nn.Linear


class TestConversionRule:
    """A layer converts if AutoModel's check allows it, no kept prefix starts its name, and both sides are
    multiples of 256."""

    @pytest.mark.parametrize(
        "name,shape,eligible",
        [
            ("transformer_blocks.0.attn.to_q", (3072, 3072), True),
            ("transformer_blocks.0.ff.net.0.proj", (12288, 3072), True),
            ("transformer_blocks.0.ff.net.2", (3072, 12288), True),
            ("context_embedder", (3072, 4096), True),
            ("blocks.0.attn.to_q", (256, 256), True),
            ("x_embedder", (3072, 64), False),
            ("proj_out", (64, 3072), False),
            ("blocks.0.ff.net.2", (5120, 4992), False),
            ("blocks.0.ff.net.0.proj", (4992, 5120), False),
            ("blocks.0.attn.to_q", (255, 256), False),
            ("condition_embedder.time_embedder.linear_1", (5120, 256), False),
            ("unsafe.proj", (5120, 5120), False),
        ],
    )
    def test_truth_table(self, monkeypatch, name, shape, eligible):
        _install_automodel_predicate(monkeypatch, lambda name, linear: not name.startswith("unsafe."))
        assert _mx_common.is_mx_training_safe_linear(name, _linear(shape)) is eligible

    def test_the_kept_prefixes_come_from_the_setting(self, monkeypatch, set_option):
        _install_automodel_predicate(monkeypatch)
        set_option("primus_turbo.mx_keep_bf16", ["blocks.1."])
        assert _mx_common.is_mx_training_safe_linear("blocks.1.attn", _linear((256, 256))) is False
        assert _mx_common.is_mx_training_safe_linear("blocks.2.attn", _linear((256, 256))) is True
        assert _mx_common.is_mx_training_safe_linear("condition_embedder.x", _linear((256, 256))) is True

    def test_an_empty_keep_list_keeps_nothing_beyond_the_other_two_checks(self, monkeypatch):
        _install_automodel_predicate(monkeypatch)
        assert _mx_common.is_mx_training_safe_linear("condition_embedder.x", _linear((256, 256)), ()) is True

    def test_a_prefix_only_matches_at_the_start_of_the_name(self, monkeypatch):
        _install_automodel_predicate(monkeypatch)
        linear = _linear((256, 256))
        assert _mx_common.is_mx_training_safe_linear("blocks.0.a", linear, ("blocks.0.",)) is False
        assert _mx_common.is_mx_training_safe_linear("xblocks.0.a", linear, ("blocks.0.",)) is True


def _count_conversions(model):
    """Run the shared walk with this rule on ``model``, built on the meta device.

    The replacement is a plain Linear on the meta device, so the count needs neither a GPU nor Primus-Turbo.
    Returns ``(converted, kept, kept_names)``.
    """

    class _Marked(torch.nn.Linear):
        pass

    kept_names = []

    def should_convert(name, linear):
        eligible = _mx_common.is_mx_training_safe_linear(name, linear)
        if not eligible:
            kept_names.append(name)
        return eligible

    def factory(linear):
        return _Marked(linear.in_features, linear.out_features, bias=linear.bias is not None, device="meta")

    converted, kept = _common.replace_linears(
        model,
        "model",
        factory=factory,
        should_convert=should_convert,
        already_converted=(_Marked,),
        log_prefix="[t]",
    )
    return converted, kept, kept_names


@requires_torch
class TestConversionCounts:
    """The rule on the two real model families, built on the meta device from explicit constructor arguments,
    so nothing is downloaded and no memory is allocated."""

    @pytest.fixture(autouse=True)
    def _automodel(self):
        pytest.importorskip("nemo_automodel._diffusers.auto_diffusion_pipeline")

    def test_flux_converts_419_layers_and_keeps_83(self):
        transformer_flux = pytest.importorskip("diffusers.models.transformers.transformer_flux")
        with torch.device("meta"):
            model = transformer_flux.FluxTransformer2DModel(
                patch_size=1,
                in_channels=64,
                out_channels=None,
                num_layers=19,
                num_single_layers=38,
                attention_head_dim=128,
                num_attention_heads=24,
                joint_attention_dim=4096,
                pooled_projection_dim=768,
                guidance_embeds=False,
                axes_dims_rope=(16, 56, 56),
            )
        converted, kept, kept_names = _count_conversions(model)
        assert (converted, kept) == (419, 83)
        assert {"x_embedder", "proj_out", "norm_out.linear"} <= set(kept_names)

    def test_wan_14b_converts_400_layers_and_keeps_6_with_the_default_list(self):
        transformer_wan = pytest.importorskip("diffusers.models.transformers.transformer_wan")
        with torch.device("meta"):
            model = transformer_wan.WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=40,
                attention_head_dim=128,
                in_channels=16,
                out_channels=16,
                text_dim=4096,
                freq_dim=256,
                ffn_dim=13824,
                num_layers=40,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
                eps=1e-6,
                image_dim=None,
                added_kv_proj_dim=None,
                rope_max_seq_len=1024,
                pos_embed_seq_len=None,
            )
        converted, kept, kept_names = _count_conversions(model)
        assert (converted, kept) == (400, 6)
        assert set(kept_names) == {
            "condition_embedder.time_embedder.linear_1",
            "condition_embedder.time_embedder.linear_2",
            "condition_embedder.time_proj",
            "condition_embedder.text_embedder.linear_1",
            "condition_embedder.text_embedder.linear_2",
            "proj_out",
        }


class TestSelector:
    """The MX linear registers between the Primus-Turbo swaps and the TE swap."""

    @staticmethod
    def _winner():
        entry = _common.active_backend()
        return entry.name if entry is not None else None

    def test_it_registers_precedence_28(self):
        by_name = {entry.name: entry for entry in _common.registered_backends()}
        assert by_name[_mx_common.BACKEND_NAME].precedence == 28
        assert by_name[_mx_common.BACKEND_NAME].precedence > by_name[_fp4_common.BACKEND_NAME].precedence
        assert by_name[_mx_common.BACKEND_NAME].precedence > by_name[fp8_linear.BACKEND_NAME].precedence
        assert by_name[_mx_common.BACKEND_NAME].precedence < by_name[te_mxfp4_linear.BACKEND_NAME].precedence

    def test_it_wins_alone(self, set_option):
        set_option("primus_turbo.mx_linear", True)
        assert self._winner() == _mx_common.BACKEND_NAME

    def test_it_wins_against_the_fp8_and_mxfp4_swaps(self, set_option):
        set_option("primus_turbo.mx_linear", True)
        set_option("primus_turbo.mxfp4_linear", True)
        set_option("primus_turbo.fp8_linear", True)
        assert self._winner() == _mx_common.BACKEND_NAME
        assert _common.is_active(_fp4_common.BACKEND_NAME) is False
        assert _common.is_active(fp8_linear.BACKEND_NAME) is False

    def test_the_te_swap_wins_against_it_with_one_warning(self, set_option, caplog, monkeypatch):
        monkeypatch.setattr(_common, "_warned_conflicts", set())
        set_option("primus_turbo.mx_linear", True)
        set_option("primus_te.mxfp4_linear", True)
        with caplog.at_level("WARNING"):
            assert self._winner() == te_mxfp4_linear.BACKEND_NAME
            self._winner()
        warnings = [r for r in caplog.records if "takes precedence" in r.getMessage()]
        assert len(warnings) == 1
        assert _mx_common.BACKEND_NAME in warnings[0].getMessage()

    @pytest.mark.parametrize(
        "requests,expected",
        [
            ((), None),
            (("primus_turbo.fp8_linear",), fp8_linear.BACKEND_NAME),
            (("primus_turbo.mxfp4_linear",), _fp4_common.BACKEND_NAME),
            (("primus_turbo.fp8_linear", "primus_turbo.mxfp4_linear"), _fp4_common.BACKEND_NAME),
            (("primus_te.mxfp4_linear",), te_mxfp4_linear.BACKEND_NAME),
            (("primus_turbo.mxfp4_linear", "primus_te.mxfp4_linear"), te_mxfp4_linear.BACKEND_NAME),
            (("primus_turbo.fp8_linear", "primus_te.mxfp4_linear"), te_mxfp4_linear.BACKEND_NAME),
        ],
    )
    def test_every_existing_request_gives_the_winner_it_gave_without_the_mx_linear(
        self, set_option, requests, expected
    ):
        for path in requests:
            set_option(path, True)
        assert self._winner() == expected


class TestPatch:
    @staticmethod
    def _patches():
        import primus.backends.automodel.patches  # noqa: F401
        from primus.core.patches.patch_registry import PatchRegistry

        return {p.id: p for p in PatchRegistry.iter_patches(backend="automodel", phase="before_train")}

    def test_the_patch_is_registered_and_off_by_default(self):
        assert self._patches()["automodel.quantization.mx_linear"].condition(None) is False

    def test_it_turns_on_when_requested(self, set_option):
        set_option("primus_turbo.mx_linear", True)
        assert self._patches()["automodel.quantization.mx_linear"].condition(None) is True

    def test_only_one_quantization_patch_is_active_when_several_are_requested(self, set_option):
        set_option("primus_turbo.mx_linear", True)
        set_option("primus_turbo.mxfp4_linear", True)
        set_option("primus_turbo.fp8_linear", True)
        patches = self._patches()
        candidates = (
            "automodel.quantization.mx_linear",
            "automodel.quantization.mxfp4_linear",
            "automodel.quantization.fp8_linear",
        )
        assert [pid for pid in candidates if patches[pid].condition(None)] == [
            "automodel.quantization.mx_linear"
        ]

    def test_every_key_is_declared(self):
        """An undeclared key is reported by the trainer as a probable typo, so a misspelling shows."""
        self._patches()
        options.load({"primus_turbo": {key: "x" for key in MX_KEYS}})
        assert options.undeclared() == []
        options.load({"primus_turbo": {"mx_lineer": True}})
        assert options.undeclared() == ["primus_turbo.mx_lineer"]

    def test_every_key_the_policy_reads_is_declared_and_every_declared_key_is_read(self):
        """A declared key that nothing reads would be dead configuration."""
        import inspect
        import re

        read = set(re.findall(r"primus_turbo\.(mx_\w+)", inspect.getsource(_mx_common)))
        assert read == set(MX_KEYS)


class TestWithoutTorch:
    def test_the_policy_module_needs_no_torch(self):
        code = (
            "import sys; sys.modules['torch']=None\n"
            "from primus.backends.automodel.quantization import _mx_common\n"
            "print(_mx_common.resolve_settings().forward)"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "mxfp8"

    @requires_torch
    def test_importing_the_swap_does_not_import_primus_turbo(self):
        """Importing Primus-Turbo's quantization configs initialises the device, and the selector's discovery
        imports every module of this package in every run, bf16 runs included."""
        code = (
            "import sys\n"
            "from primus.backends.automodel.quantization import _common\n"
            "before = {m for m in sys.modules if m.startswith('primus_turbo')}\n"
            "from primus.backends.automodel.quantization import mx_linear\n"
            "print(sorted({m for m in sys.modules if m.startswith('primus_turbo')} - before))"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]"


def _install_fake_turbo(monkeypatch, *, float8_fields=None, with_gemm_fp8=True):
    """Stand-ins for the parts of Primus-Turbo that the layer touches: the two configuration classes, the
    enums they take, ``BackendType``, ``PrecisionType``, a backend manager that pins and tunes nothing, and
    ``gemm_fp8``, which computes a plain matmul (so autograd works) and records every call.
    ``float8_fields`` replaces the fields of the fake ``Float8QuantConfig`` and
    ``with_gemm_fp8=False`` leaves ``gemm_fp8`` out, to stand in for a Primus-Turbo without #800 and #826.

    Every real ``primus_turbo`` module is removed from ``sys.modules`` first (``monkeypatch`` restores them):
    a real submodule left by an earlier import, such as ``ops.gemm_fp8`` from the GPU probe, would otherwise
    satisfy a from-import that the fake leaves out."""
    import dataclasses

    calls = []

    class Granularity(enum.Enum):
        MX_BLOCKWISE = 4

    class Backend(enum.Enum):
        AITER = 3
        FLYDSL = 7

    class Precision(enum.Enum):
        FP8 = 1
        FP4 = 3

    class NoBackendManager:
        """The job pins no library and tunes nothing, so the override warning stays quiet."""

        @staticmethod
        def get_gemm_backend(precision):
            return None

        @staticmethod
        def auto_tune_enabled():
            return False

    class Fmt(enum.Enum):
        E4M3 = 1
        E2M1_X2 = 3

    class Scale(enum.Enum):
        E8M0 = 2

    @dataclasses.dataclass
    class Fp4Config:
        format: Fmt = Fmt.E2M1_X2
        granularity: Granularity = Granularity.MX_BLOCKWISE
        scale_dtype: Scale = Scale.E8M0
        block_size: int = 32
        use_gradient_sr: bool = False
        use_preshuffle: bool = False
        scale_rounding_mode: int = 0
        default_backend: Backend = None

    fields = [
        ("format", Fmt, Fmt.E4M3),
        ("granularity", Granularity, None),
        ("scale_dtype", Scale, None),
        ("block_size", int, None),
        ("default_backend", Backend, None),
        ("dgrad_format", Fmt, None),
        ("wgrad_format", Fmt, None),
        ("fp4_backward", Fp4Config, None),
    ]
    if float8_fields is not None:
        fields = [f for f in fields if f[0] in float8_fields]
    Fp8Config = dataclasses.make_dataclass(
        "Float8QuantConfig",
        [(name, kind, dataclasses.field(default=default)) for name, kind, default in fields],
    )

    def gemm_fp8(
        a, b, trans_a=False, trans_b=False, out_dtype=None, config=None, fuse_bgrad_accum_pattern=None
    ):
        calls.append(
            dict(
                a=tuple(a.shape),
                b=tuple(b.shape),
                a_contiguous=a.is_contiguous(),
                trans_a=trans_a,
                trans_b=trans_b,
                out_dtype=out_dtype,
                config=config,
            )
        )
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    contents = {
        "primus_turbo.pytorch.core.low_precision": dict(
            Float4QuantConfig=Fp4Config,
            Float8QuantConfig=Fp8Config,
            Format=Fmt,
            ScaleDtype=Scale,
            ScalingGranularity=Granularity,
        ),
        "primus_turbo.pytorch.core.backend": dict(
            BackendType=Backend, PrecisionType=Precision, GlobalBackendManager=NoBackendManager
        ),
        "primus_turbo.pytorch.ops": dict(gemm_fp8=gemm_fp8) if with_gemm_fp8 else {},
    }
    for name in list(sys.modules):
        if name == "primus_turbo" or name.startswith("primus_turbo."):
            monkeypatch.delitem(sys.modules, name)
    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.core"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, attrs in contents.items():
        module = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, value)
        monkeypatch.setitem(sys.modules, name, module)
    return types.SimpleNamespace(
        calls=calls, Granularity=Granularity, Backend=Backend, Format=Fmt, Scale=Scale, Fp4Config=Fp4Config
    )


@requires_torch
class TestRouting:
    """The layer against stand-ins for Primus-Turbo: which call it makes, with which operands and which
    configuration. The numbers of the real operation are checked on a GPU below."""

    @pytest.fixture
    def fake(self, monkeypatch):
        _install_automodel_predicate(monkeypatch)
        return _install_fake_turbo(monkeypatch)

    @staticmethod
    def _data(tokens=300):
        torch.manual_seed(0)
        x = torch.randn(3, tokens // 3, 256, dtype=torch.bfloat16)
        w = torch.randn(768, 256, dtype=torch.bfloat16) * 0.05
        b = torch.randn(768, dtype=torch.bfloat16)
        g = torch.randn(3, tokens // 3, 768, dtype=torch.bfloat16)
        return x, w, b, g

    @staticmethod
    def _layer(w, b):
        from primus.backends.automodel.quantization import mx_linear

        layer = mx_linear.MXLinear(256, 768, bias=True, device="cpu", dtype=torch.bfloat16)
        with torch.no_grad():
            layer.weight.copy_(w)
            layer.bias.copy_(b)
        return layer

    def test_the_forward_is_one_gemm_fp8_call_on_the_flattened_input(self, fake):
        x, w, b, g = self._data()
        out = self._layer(w, b)(x)
        assert len(fake.calls) == 1
        call = fake.calls[0]
        assert (call["a"], call["b"]) == ((300, 256), (768, 256))
        assert (call["trans_a"], call["trans_b"], call["out_dtype"]) == (False, True, torch.bfloat16)
        assert out.shape == (3, 100, 768)

    def test_the_operation_gets_a_contiguous_input_and_no_token_padding(self, fake):
        """The operation raises on a non-contiguous operand and pads the token count itself, so the layer
        hands it the flattened input as it is, 300 rows, made contiguous."""
        x, w, b, g = self._data()
        self._layer(w, b)(x)
        assert fake.calls[-1]["a"] == (300, 256)
        assert fake.calls[-1]["a_contiguous"] is True
        non_contiguous = torch.randn(256, 300, dtype=torch.bfloat16).t()
        assert not non_contiguous.is_contiguous()
        self._layer(w, b)(non_contiguous)
        assert fake.calls[-1]["a"] == (300, 256)
        assert fake.calls[-1]["a_contiguous"] is True

    def test_the_configuration_is_an_mxfp8_forward_with_an_mxfp4_backward(self, fake):
        x, w, b, g = self._data()
        self._layer(w, b)(x)
        config = fake.calls[0]["config"]
        assert config.format is fake.Format.E4M3
        assert config.granularity is fake.Granularity.MX_BLOCKWISE
        assert config.block_size == 32
        assert config.scale_dtype is fake.Scale.E8M0
        assert config.dgrad_format is fake.Format.E2M1_X2
        assert config.wgrad_format is fake.Format.E2M1_X2
        assert config.default_backend is fake.Backend.FLYDSL
        backward = config.fp4_backward
        assert isinstance(backward, fake.Fp4Config)
        # No stochastic rounding and no preshuffle: the preshuffled scales are AITER's layout, which FlyDSL
        # refuses. The same library is the default of the backward GEMMs.
        assert backward.use_gradient_sr is False
        assert backward.use_preshuffle is False
        assert backward.default_backend is fake.Backend.FLYDSL
        assert backward.scale_rounding_mode == 1

    @pytest.mark.parametrize("mode", [0, 1, 2])
    def test_the_scale_rounding_mode_goes_to_the_backward_configuration_only(self, fake, set_option, mode):
        set_option("primus_turbo.mx_scale_rounding_mode", mode)
        x, w, b, g = self._data()
        self._layer(w, b)(x)
        config = fake.calls[0]["config"]
        assert config.fp4_backward.scale_rounding_mode == mode
        assert not hasattr(config, "scale_rounding_mode")

    def test_each_layer_builds_its_configuration_once(self, fake):
        x, w, b, g = self._data()
        layer = self._layer(w, b)
        layer(x)
        layer(x)
        assert fake.calls[0]["config"] is fake.calls[1]["config"] is layer.gemm_config

    def test_the_output_and_every_gradient_match_a_plain_linear(self, fake):
        """The stand-in computes a plain matmul, so a layer that wires its operands as the operation expects
        gives the numbers of ``torch.nn.functional.linear``, bias included."""
        x, w, b, g = self._data()
        layer = self._layer(w, b)
        x_leaf = x.clone().requires_grad_(True)
        out = layer(x_leaf)
        out.backward(g)

        reference = torch.nn.Linear(256, 768, dtype=torch.bfloat16)
        with torch.no_grad():
            reference.weight.copy_(w)
            reference.bias.copy_(b)
        x_ref = x.clone().requires_grad_(True)
        expected = reference(x_ref)
        expected.backward(g)

        assert out.shape == (3, 100, 768)
        tolerance = dict(rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out, expected, **tolerance)
        torch.testing.assert_close(x_leaf.grad, x_ref.grad, **tolerance)
        torch.testing.assert_close(layer.weight.grad, reference.weight.grad, **tolerance)
        torch.testing.assert_close(layer.bias.grad, reference.bias.grad, **tolerance)

    def test_the_swap_converts_logs_one_summary_line_and_names_each_layer(self, fake, caplog):
        from primus.backends.automodel.quantization import mx_linear

        model = torch.nn.Sequential(
            OrderedDict(
                proj=torch.nn.Linear(256, 512),
                narrow=torch.nn.Linear(64, 256),
                condition_embedder=torch.nn.Sequential(torch.nn.Linear(256, 256)),
            )
        )
        with caplog.at_level("INFO"):
            converted = mx_linear.replace_linears(model, "m", fp8_safe_only=True)
        assert converted == 1
        assert isinstance(model.proj, mx_linear.MXLinear)
        assert type(model.narrow) is torch.nn.Linear
        assert type(model.condition_embedder[0]) is torch.nn.Linear
        summaries = [r.getMessage() for r in caplog.records if r.name == mx_linear.__name__]
        assert summaries == [
            "[PrimusTurbo-MX] m: 1 -> MXLinear, 2 kept in bf16 (forward=mxfp8 backward=mxfp4 "
            "scale_rounding_mode=1 gemm_backend=flydsl keep_bf16=condition_embedder.)"
        ]
        assert model.proj.layer_name == "m.proj"

    def test_a_second_swap_converts_nothing(self, fake):
        from primus.backends.automodel.quantization import mx_linear

        model = torch.nn.Sequential(torch.nn.Linear(256, 512))
        assert mx_linear.replace_linears(model, "m") == 1
        assert mx_linear.replace_linears(model, "m") == 0

    def test_the_swap_checks_for_a_backend_override_once_and_only_when_it_converts(self, fake, monkeypatch):
        from primus.backends.automodel.quantization import mx_linear

        calls = []
        monkeypatch.setattr(_mx_common, "warn_if_backend_overridden", lambda *args: calls.append(args))
        model = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.Linear(256, 512))
        assert mx_linear.replace_linears(model, "m") == 2
        assert len(calls) == 1
        assert mx_linear.replace_linears(model, "m") == 0
        assert len(calls) == 1

    def test_operands_that_are_not_bf16_raise_an_error_that_names_the_layer(self, fake):
        from primus.backends.automodel.quantization import mx_linear

        model = torch.nn.Sequential(torch.nn.Linear(256, 512))
        mx_linear.replace_linears(model, "m")
        with pytest.raises(ValueError, match=r"m\.0: the MX linear needs BF16 operands"):
            model[0](torch.randn(4, 256))

    def test_install_rebinds_the_symbol(self, monkeypatch):
        from primus.backends.automodel.quantization import mx_linear

        pipeline = types.ModuleType("nemo_automodel._diffusers.auto_diffusion_pipeline")
        parent = types.ModuleType("nemo_automodel._diffusers")
        parent.auto_diffusion_pipeline = pipeline
        root = types.ModuleType("nemo_automodel")
        root._diffusers = parent
        monkeypatch.setitem(sys.modules, "nemo_automodel", root)
        monkeypatch.setitem(sys.modules, "nemo_automodel._diffusers", parent)
        monkeypatch.setitem(sys.modules, pipeline.__name__, pipeline)
        model_config = types.SimpleNamespace()
        assert mx_linear.install(model_config) is True
        assert pipeline._replace_linear_with_transformer_engine is mx_linear.replace_linears
        assert model_config.transformer_engine_linear is True


@requires_torch
class TestSupportCheck:
    """A Primus-Turbo without the MXFP4 backward of #800 and #826 stops the run at swap time, naming both."""

    @pytest.mark.parametrize(
        "kept,missing",
        [
            (("format", "granularity", "scale_dtype", "block_size", "default_backend"), "dgrad_format"),
            (
                ("format", "granularity", "scale_dtype", "block_size", "default_backend", "dgrad_format"),
                "fp4_backward",
            ),
            (("format", "granularity", "scale_dtype", "block_size"), "default_backend"),
        ],
    )
    def test_a_config_without_the_backward_fields_is_refused(self, monkeypatch, kept, missing):
        _install_automodel_predicate(monkeypatch)
        _install_fake_turbo(monkeypatch, float8_fields=kept)
        from primus.backends.automodel.quantization import mx_linear

        model = torch.nn.Sequential(torch.nn.Linear(256, 256))
        with pytest.raises(RuntimeError) as error:
            mx_linear.replace_linears(model, "m")
        message = str(error.value)
        assert "AMD-AGI/Primus-Turbo#800 and #826" in message
        assert missing in message
        assert type(model[0]) is torch.nn.Linear

    def test_a_primus_turbo_without_gemm_fp8_is_refused(self, monkeypatch):
        _install_automodel_predicate(monkeypatch)
        _install_fake_turbo(monkeypatch, with_gemm_fp8=False)
        from primus.backends.automodel.quantization import mx_linear

        model = torch.nn.Sequential(torch.nn.Linear(256, 256))
        with pytest.raises(RuntimeError, match="AMD-AGI/Primus-Turbo#800 and #826"):
            mx_linear.replace_linears(model, "m")
        assert type(model[0]) is torch.nn.Linear

    def test_a_missing_primus_turbo_is_refused(self, monkeypatch):
        _install_automodel_predicate(monkeypatch)
        for name in list(sys.modules):
            if name == "primus_turbo" or name.startswith("primus_turbo."):
                monkeypatch.delitem(sys.modules, name)
        monkeypatch.setitem(sys.modules, "primus_turbo", None)
        from primus.backends.automodel.quantization import mx_linear

        model = torch.nn.Sequential(torch.nn.Linear(256, 256))
        with pytest.raises(RuntimeError, match="AMD-AGI/Primus-Turbo#800 and #826"):
            mx_linear.replace_linears(model, "m")
        assert type(model[0]) is torch.nn.Linear

    def test_the_settings_are_checked_first(self, monkeypatch, set_option):
        """A bad setting is reported as such, also on a Primus-Turbo that would be refused as well."""
        _install_automodel_predicate(monkeypatch)
        _install_fake_turbo(monkeypatch, with_gemm_fp8=False)
        from primus.backends.automodel.quantization import mx_linear

        set_option("primus_turbo.mx_scale_rounding_mode", 7)
        with pytest.raises(ValueError, match="primus_turbo.mx_scale_rounding_mode="):
            mx_linear.replace_linears(torch.nn.Sequential(torch.nn.Linear(256, 256)), "m")


# ---------------------------------------------------------------------------------------------------------
# The cases below need a GPU where Primus-Turbo reports MXFP8 and MXFP4 support.
# ---------------------------------------------------------------------------------------------------------

_TURBO_ENV = (
    "PRIMUS_TURBO_GEMM_BACKEND",
    "PRIMUS_TURBO_AUTO_TUNE",
    "PRIMUS_TURBO_STRICT_DISPATCH",
    "PRIMUS_TURBO_DISPATCH_REPORT",
)
# The settings the GPU cases start from: the library for each precision, and no autotuning, which keeps
# repeated runs identical. The other two settings are off unless a case sets them.
_FIXED_LIBRARY = {
    "PRIMUS_TURBO_GEMM_BACKEND": "fp8:flydsl,fp4:flydsl",
    "PRIMUS_TURBO_AUTO_TUNE": "0",
    "PRIMUS_TURBO_STRICT_DISPATCH": None,
    "PRIMUS_TURBO_DISPATCH_REPORT": None,
}


@contextlib.contextmanager
def turbo_env(**overrides):
    """Set Primus-Turbo's environment settings for the block, and put every one back afterwards.

    Primus-Turbo parses each setting at its first read and caches it, so a change has no effect until the
    cache is dropped: ``envs.set_env`` drops that setting's, ``GlobalBackendManager.reset()`` drops the
    backend settings' and the dispatchers' tuned choices. Both run again on the way out, also when the body
    raises, so the next test in the process starts from the environment it had.
    """
    import primus_turbo.common.envs as envs
    from primus_turbo.pytorch.core.backend import GlobalBackendManager

    saved = {name: os.environ.get(name) for name in _TURBO_ENV}
    try:
        for name, value in {**_FIXED_LIBRARY, **overrides}.items():
            envs.set_env(name, value)
        GlobalBackendManager.reset()
        yield
    finally:
        for name, value in saved.items():
            envs.set_env(name, value)
        GlobalBackendManager.reset()


SHAPES = {"to_q": (3072, 3072), "ff_up": (3072, 12288)}  # (in_features, out_features)
TOKENS = 8192
# Aligned, off a multiple of 128 but on one of 64, and off both with a block half real and half padding.
TOKEN_COUNTS = (8192, 8000, 8100)


def _make_data(tokens, n_in, n_out, seed=11):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, n_in, device="cuda", dtype=torch.bfloat16, generator=generator)
    w = torch.randn(n_out, n_in, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.02
    g = torch.randn(tokens, n_out, device="cuda", dtype=torch.bfloat16, generator=generator)
    return x, w, g


def _make_layer(w, bias=None):
    from primus.backends.automodel.quantization import mx_linear

    layer = mx_linear.MXLinear(
        w.shape[1], w.shape[0], bias=bias is not None, device="cuda", dtype=torch.bfloat16
    )
    with torch.no_grad():
        layer.weight.copy_(w)
        if bias is not None:
            layer.bias.copy_(bias)
    return layer


def _run_layer(call, layer, x, g):
    """Output and gradients of ``call(x)`` backpropagated with ``g``, where ``call`` runs ``layer``."""
    layer.zero_grad(set_to_none=True)
    x_leaf = x.detach().clone().requires_grad_(True)
    out = call(x_leaf)
    out.backward(g)
    torch.cuda.synchronize()
    return {
        "out": out.detach(),
        "gx": x_leaf.grad,
        "gw": layer.weight.grad.clone(),
        "gb": None if layer.bias is None else layer.bias.grad.clone(),
    }


def _relative_error(value, truth):
    return ((value.float() - truth).norm() / truth.norm()).item()


def _fp32_truth(x, w, g):
    x32, w32, g32 = x.float(), w.float(), g.float()
    return {"out": x32 @ w32.t(), "gx": g32 @ w32, "gw": g32.t() @ x32}


def _run_reference(fn, x, w, g):
    """Output and gradients of ``fn(x, w)`` backpropagated with ``g``."""
    x_leaf = x.detach().clone().requires_grad_(True)
    w_leaf = w.detach().clone().requires_grad_(True)
    out = fn(x_leaf, w_leaf)
    out.backward(g)
    torch.cuda.synchronize()
    return {"out": out.detach(), "gx": x_leaf.grad, "gw": w_leaf.grad}


def _mxfp8_operation():
    """Primus-Turbo's public all-MXFP8 ``gemm_fp8``: the recipe of the layer's forward, found independently
    of the configuration the layer builds."""
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )
    from primus_turbo.pytorch.ops import gemm_fp8

    config = Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
    )
    return lambda x, w: gemm_fp8(x, w, False, True, torch.bfloat16, config)


def _mxfp4_operation(mode):
    """Primus-Turbo's public ``gemm_fp4``: the recipe of the layer's two gradients."""
    from primus_turbo.pytorch.core.low_precision import Float4QuantConfig
    from primus_turbo.pytorch.ops import gemm_fp4

    config = Float4QuantConfig(use_preshuffle=False, use_gradient_sr=False, scale_rounding_mode=mode)
    return lambda x, w: gemm_fp4(x, w, False, True, torch.bfloat16, config)


def _direct_config(mode):
    """The configuration of a direct ``gemm_fp8`` call that the layer is meant to reproduce, built here from
    Primus-Turbo's public classes and not from the layer's own helper, so a mapping mistake in the helper
    shows as a difference."""
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import (
        Float4QuantConfig,
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )

    return Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        default_backend=BackendType.FLYDSL,
        dgrad_format=Format.E2M1_X2,
        wgrad_format=Format.E2M1_X2,
        fp4_backward=Float4QuantConfig(
            use_gradient_sr=False,
            use_preshuffle=False,
            scale_rounding_mode=mode,
            default_backend=BackendType.FLYDSL,
        ),
    )


class _Direct(torch.nn.Module if torch is not None else object):
    """``gemm_fp8`` called directly with a configuration, then the bias in the output dtype, as the layer adds
    it. Holds its own copy of the weight and the bias."""

    def __init__(self, w, bias, config):
        super().__init__()
        self.weight = torch.nn.Parameter(w.detach().clone())
        self.bias = None if bias is None else torch.nn.Parameter(bias.detach().clone())
        self.config = config

    def forward(self, x):
        from primus_turbo.pytorch.ops import gemm_fp8

        out = gemm_fp8(
            x, self.weight, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=self.config
        )
        return out if self.bias is None else out + self.bias


def _compare(case, mine, theirs, keys):
    """Byte-for-byte comparison of the tensors in ``keys``, naming the case and each one that differs."""
    bad = {}
    for key in keys:
        a, b = mine[key], theirs[key]
        if a.shape != b.shape:
            bad[key] = f"shapes {tuple(a.shape)} and {tuple(b.shape)}"
        elif not torch.equal(a, b):
            differing = int((a.view(torch.int16) != b.view(torch.int16)).sum())
            bad[key] = f"{differing} of {a.numel()} elements differ"
    assert not bad, f"{case}: not byte-identical: {bad}"


@requires_torch
@requires_mx_gpu
class TestOnGpu:
    @pytest.fixture(autouse=True)
    def _fixed_library(self):
        with turbo_env(PRIMUS_TURBO_STRICT_DISPATCH="1"):
            yield

    @pytest.mark.parametrize("shape", SHAPES)
    def test_the_forward_matches_primus_turbos_mxfp8_path_byte_for_byte(self, shape):
        """Independent of the configuration the layer builds: the all-MXFP8 ``gemm_fp8`` is the recipe the
        layer's forward is meant to have. Aligned tokens only, which is what that operation was run at."""
        x, w, g = _make_data(TOKENS, *SHAPES[shape])
        reference = _run_reference(_mxfp8_operation(), x, w, g)
        layer = _make_layer(w)
        result = _run_layer(layer, layer, x, g)
        assert torch.equal(result["out"], reference["out"])

    @pytest.mark.parametrize("tokens", (TOKENS, 8000))
    @pytest.mark.parametrize("mode", [0, 1])
    @pytest.mark.parametrize("shape", SHAPES)
    def test_both_gradients_match_primus_turbos_mxfp4_path_byte_for_byte(
        self, set_option, shape, mode, tokens
    ):
        """Independent of the configuration the layer builds: ``gemm_fp4`` with raw scales and no stochastic
        rounding is the recipe the layer's gradients are meant to have. 8100 tokens are left out because
        ``gemm_fp4`` cannot run FlyDSL at a token count off a multiple of 64."""
        set_option("primus_turbo.mx_scale_rounding_mode", mode)
        x, w, g = _make_data(tokens, *SHAPES[shape])
        reference = _run_reference(_mxfp4_operation(mode), x, w, g)
        layer = _make_layer(w)
        result = _run_layer(layer, layer, x, g)
        assert torch.equal(result["gx"], reference["gx"])
        assert torch.equal(result["gw"], reference["gw"])

    @pytest.mark.parametrize("tokens", TOKEN_COUNTS)
    @pytest.mark.parametrize("mode", [0, 1])
    @pytest.mark.parametrize("shape", SHAPES)
    def test_output_and_gradients_match_direct_gemm_fp8_calls_byte_for_byte(
        self, set_option, shape, mode, tokens
    ):
        """The layer against ``gemm_fp8`` called with the same configuration: the output, the input gradient
        and both parameter gradients, at an aligned token count and at two that are not."""
        set_option("primus_turbo.mx_scale_rounding_mode", mode)
        n_in, n_out = SHAPES[shape]
        x, w, g = _make_data(tokens, n_in, n_out)
        bias = torch.randn(n_out, device="cuda", dtype=torch.bfloat16)
        direct = _Direct(w, bias, _direct_config(mode))
        reference = _run_layer(direct, direct, x, g)
        layer = _make_layer(w, bias)
        result = _run_layer(layer, layer, x, g)
        assert result["out"].shape == (tokens, n_out)
        _compare(f"{shape}-mode{mode}-tokens{tokens}", result, reference, ("out", "gx", "gw", "gb"))

    @pytest.mark.parametrize("tokens", TOKEN_COUNTS)
    @pytest.mark.parametrize("mode", [0, 1])
    @pytest.mark.parametrize("shape", SHAPES)
    def test_compiled_with_no_graph_breaks_matches_eager_and_the_direct_call(
        self, set_option, shape, mode, tokens
    ):
        """Counts graph breaks as ``test_fp8_compile_graph_breaks.py`` does, then compiles the layer with
        ``fullgraph=True`` and compares it with the eager layer and with the direct call. The bias gradient is
        a sum the compiler may order differently, so it is left out."""
        from torch._inductor import config as inductor_config

        set_option("primus_turbo.mx_scale_rounding_mode", mode)
        n_in, n_out = SHAPES[shape]
        x, w, g = _make_data(tokens, n_in, n_out)
        bias = torch.randn(n_out, device="cuda", dtype=torch.bfloat16)
        direct = _Direct(w, bias, _direct_config(mode))
        reference = _run_layer(direct, direct, x, g)
        layer = _make_layer(w, bias)
        eager = _run_layer(layer, layer, x, g)
        with inductor_config.patch(compile_threads=1):
            torch._dynamo.reset()
            try:
                explanation = torch._dynamo.explain(layer)(x)
                assert explanation.graph_break_count == 0, explanation.break_reasons
                torch._dynamo.reset()
                compiled = _run_layer(torch.compile(layer, fullgraph=True, dynamic=False), layer, x, g)
            finally:
                torch._dynamo.reset()
        keys = ("out", "gx", "gw")
        _compare(f"compiled-vs-eager-{shape}-mode{mode}-tokens{tokens}", compiled, eager, keys)
        _compare(f"compiled-vs-direct-{shape}-mode{mode}-tokens{tokens}", compiled, reference, keys)

    def test_a_module_that_breaks_the_graph_on_purpose_is_counted(self):
        """The control of the case above: without it a count of zero could mean that nothing was counted."""
        from torch._inductor import config as inductor_config

        class _BreaksOnPurpose(torch.nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer

            def forward(self, x):
                # A break before the first operation is not counted, because the empty graph before it is
                # never compiled.
                x = x + 0
                torch._dynamo.graph_break()
                return self.layer(x)

        x, w, g = _make_data(TOKENS, *SHAPES["to_q"])
        layer = _make_layer(w, torch.randn(w.shape[0], device="cuda", dtype=torch.bfloat16))
        with inductor_config.patch(compile_threads=1):
            torch._dynamo.reset()
            try:
                control = torch._dynamo.explain(_BreaksOnPurpose(layer))(x)
            finally:
                torch._dynamo.reset()
        assert control.graph_break_count >= 1

    @pytest.mark.parametrize("shape", SHAPES)
    def test_the_scale_rounding_mode_reaches_the_gradients(self, set_option, shape):
        """Without this a layer that dropped the mode would still match the mode-0 direct call above."""
        x, w, g = _make_data(TOKENS, *SHAPES[shape])
        results = {}
        for mode in (0, 1):
            set_option("primus_turbo.mx_scale_rounding_mode", mode)
            layer = _make_layer(w)
            results[mode] = _run_layer(layer, layer, x, g)
        # The mode belongs to the MXFP4 quantizers of the backward, so the MXFP8 forward does not change.
        assert torch.equal(results[0]["out"], results[1]["out"])
        assert not torch.equal(results[0]["gx"], results[1]["gx"])
        assert not torch.equal(results[0]["gw"], results[1]["gw"])

    @pytest.mark.parametrize("shape", SHAPES)
    def test_error_against_an_fp32_truth_is_under_bounds(self, shape):
        x, w, g = _make_data(TOKENS, *SHAPES[shape])
        truth = _fp32_truth(x, w, g)
        layer = _make_layer(w)
        mx = _run_layer(layer, layer, x, g)
        linear = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            linear.weight.copy_(w)
        bf16 = _run_layer(linear, linear, x, g)
        # The MXFP8 forward is accurate to about a twentieth of the output's norm and the MXFP4 gradients to
        # about a fifth of theirs. A quantizer that loses part of its input is far outside these bounds.
        for key, bound in (("out", 0.06), ("gx", 0.25), ("gw", 0.25)):
            assert _relative_error(mx[key], truth[key]) < bound, key
            assert _relative_error(bf16[key], truth[key]) < 0.01, key

    def test_a_3d_input_matches_the_same_tokens_as_2d(self):
        x, w, g = _make_data(TOKENS, *SHAPES["to_q"])
        layer = _make_layer(w)
        flat = _run_layer(layer, layer, x, g)
        batched = _run_layer(
            layer, layer, x.view(32, TOKENS // 32, -1).contiguous(), g.view(32, TOKENS // 32, -1).contiguous()
        )
        assert batched["out"].shape == (32, TOKENS // 32, w.shape[0])
        assert torch.equal(batched["out"].reshape(TOKENS, -1), flat["out"])
        assert torch.equal(batched["gx"].reshape(TOKENS, -1), flat["gx"])
        assert torch.equal(batched["gw"], flat["gw"])

    def test_a_non_contiguous_input_gives_the_result_of_its_contiguous_copy(self):
        """The operation raises on a non-contiguous operand, so the layer makes the input contiguous first."""
        x, w, g = _make_data(TOKENS, *SHAPES["to_q"])
        strided = x.t().contiguous().t()
        assert not strided.is_contiguous() and torch.equal(strided, x)
        layer = _make_layer(w)
        assert torch.equal(layer(strided), layer(x))

    def test_the_bias_gradient_matches_a_linears_and_the_bias_is_added_once(self):
        x, w, g = _make_data(TOKENS, *SHAPES["to_q"])
        bias = torch.randn(w.shape[0], device="cuda", dtype=torch.bfloat16)
        layer = _make_layer(w, bias)
        with_bias = _run_layer(layer, layer, x, g)
        without = _make_layer(w)
        no_bias = _run_layer(without, without, x, g)
        # The bias is added after the GEMM in the output dtype, so the sum is exactly the two parts.
        assert torch.equal(with_bias["out"], no_bias["out"] + bias)
        assert torch.equal(with_bias["gx"], no_bias["gx"])
        assert torch.equal(with_bias["gw"], no_bias["gw"])
        linear = torch.nn.Linear(w.shape[1], w.shape[0], device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            linear.weight.copy_(w)
            linear.bias.copy_(bias)
        expected = _run_layer(linear, linear, x, g)
        assert torch.equal(with_bias["gb"], expected["gb"])

    def test_strict_dispatch_raises_for_x_embedders_forward_when_the_library_is_not_fixed(self):
        """FlyDSL refuses a sum over 64 values and the layer's default is FlyDSL, so another library would
        take the GEMM. With the job's library setting absent the dispatcher reports the fallback, and strict
        dispatch turns that report into an error. A fixed library would instead fail with 'User specified
        backend', which does not name the strict setting."""
        from primus.backends.automodel.quantization import mx_linear

        layer = mx_linear.MXLinear(64, 3072, bias=True, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(TOKENS, 64, device="cuda", dtype=torch.bfloat16)
        with turbo_env(PRIMUS_TURBO_GEMM_BACKEND=None, PRIMUS_TURBO_STRICT_DISPATCH="1"):
            with pytest.raises(RuntimeError) as error:
                layer(x)
        message = str(error.value)
        assert "FLYDSL" in message
        assert "PRIMUS_TURBO_STRICT_DISPATCH=1 forbids falling back to" in message

    @pytest.mark.parametrize("fixed,source", [(True, "user"), (False, "default")])
    def test_the_record_shows_flydsl_serving_every_gemm(self, tmp_path, fixed, source):
        """With the library fixed the record names the user's setting as the source, and without it the
        layer's own default, which is FlyDSL as well. One forward GEMM and two backward GEMMs."""
        from primus_turbo.pytorch.core.backend import (
            dump_dispatch_report,
            reset_dispatch_report,
        )

        n_in, n_out = SHAPES["ff_up"]
        x, w, g = _make_data(TOKENS, n_in, n_out)
        layer = _make_layer(w)
        path = tmp_path / "dispatch.json"
        overrides = {} if fixed else {"PRIMUS_TURBO_GEMM_BACKEND": None}
        with turbo_env(
            PRIMUS_TURBO_DISPATCH_REPORT=str(tmp_path / "dispatch-{rank}.json"),
            PRIMUS_TURBO_STRICT_DISPATCH="1",
            **overrides,
        ):
            reset_dispatch_report()
            _run_layer(layer, layer, x, g)
            dump_dispatch_report(str(path))
            reset_dispatch_report()
        report = json.loads(path.read_text())
        assert set(report) == {"totals", "shapes"}
        fp8, fp4 = "GEMMFP8KernelDispatcher", "GEMMFP4KernelDispatcher"
        totals = {
            (r["dispatcher"], r["backend"], r["source"]): r["calls"]
            for r in report["totals"]
            if r["dispatcher"] in (fp8, fp4)
        }
        assert totals == {(fp8, "FLYDSL", source): 1, (fp4, "FLYDSL", source): 2}
        forward = [r for r in report["shapes"] if r["dispatcher"] == fp8]
        assert len(forward) == 1
        assert forward[0]["shape"].startswith(f"({TOKENS}, {n_out}, {n_in},")


@requires_torch
@requires_mx_gpu
class TestBackendOverrideWarning:
    """The swap warns when Primus-Turbo's GEMM backend setting or auto-tune moves the GEMMs off the layer's
    library."""

    @pytest.mark.parametrize(
        "pin,auto_tune,expected,words",
        [
            (None, "0", 0, ()),
            ("fp8:flydsl,fp4:flydsl", "1", 0, ()),  # a pin wins over auto-tune
            ("fp4:hipblaslt", "0", 1, ("backward", "HIPBLASLT")),
            (None, "1", 1, ("forward and backward", "auto-tune")),
        ],
    )
    def test_a_pin_off_the_layers_library_or_auto_tune_on_an_unpinned_stage_warns(
        self, caplog, pin, auto_tune, expected, words
    ):
        with turbo_env(PRIMUS_TURBO_GEMM_BACKEND=pin, PRIMUS_TURBO_AUTO_TUNE=auto_tune):
            with caplog.at_level("WARNING", logger=_mx_common.__name__):
                _mx_common.warn_if_backend_overridden("flydsl", "[test]")
        warnings = [r.getMessage() for r in caplog.records if r.name == _mx_common.__name__]
        assert len(warnings) == expected
        for word in words:
            assert word in warnings[0]


@requires_torch
class TestBackendOverrideWarningRules:
    """The warning's rules against a stand-in for Primus-Turbo's backend manager."""

    @pytest.fixture
    def manager(self, monkeypatch):
        """Install the fake Turbo and return a function that sets each stage's pin and global auto-tune."""
        _install_fake_turbo(monkeypatch)
        module = sys.modules["primus_turbo.pytorch.core.backend"]

        def configure(forward=None, backward=None, auto_tune=False):
            choices = {module.PrecisionType.FP8: forward, module.PrecisionType.FP4: backward}
            monkeypatch.setattr(
                module,
                "GlobalBackendManager",
                types.SimpleNamespace(
                    get_gemm_backend=lambda precision: choices[precision],
                    auto_tune_enabled=lambda: auto_tune,
                ),
            )
            return module

        return configure

    @staticmethod
    def _warnings(caplog):
        with caplog.at_level("WARNING", logger=_mx_common.__name__):
            _mx_common.warn_if_backend_overridden("flydsl", "[test]")
        return [r.getMessage() for r in caplog.records if r.name == _mx_common.__name__]

    def test_nothing_set_does_not_warn(self, manager, caplog):
        manager()
        assert self._warnings(caplog) == []

    def test_a_pin_to_the_layers_library_wins_over_auto_tune_and_does_not_warn(self, manager, caplog):
        flydsl = manager().BackendType.FLYDSL
        manager(
            forward=types.SimpleNamespace(backend=flydsl, auto_tune=False),
            backward=flydsl,
            auto_tune=True,
        )
        assert self._warnings(caplog) == []

    def test_a_backward_pin_off_the_layers_library_warns_once(self, manager, caplog):
        aiter = manager().BackendType.AITER
        manager(backward=types.SimpleNamespace(backend=aiter, auto_tune=False))
        warnings = self._warnings(caplog)
        assert len(warnings) == 1
        for word in ("backward", "AITER", "mx_gemm_backend=flydsl"):
            assert word in warnings[0]

    def test_global_auto_tune_with_nothing_pinned_warns_for_both_stages(self, manager, caplog):
        manager(auto_tune=True)
        warnings = self._warnings(caplog)
        assert len(warnings) == 1
        assert "forward and backward" in warnings[0]

    def test_auto_tune_on_the_forward_alone_warns_for_the_forward_only(self, manager, caplog):
        manager(forward=types.SimpleNamespace(backend=None, auto_tune=True))
        warnings = self._warnings(caplog)
        assert len(warnings) == 1
        assert "forward" in warnings[0]
        assert "backward" not in warnings[0]

    def test_a_malformed_setting_raises_at_the_swap(self, manager, caplog, monkeypatch):
        module = manager()

        def parse_error(precision):
            raise KeyError("BOGUS")

        monkeypatch.setattr(
            module,
            "GlobalBackendManager",
            types.SimpleNamespace(get_gemm_backend=parse_error, auto_tune_enabled=lambda: False),
        )
        with pytest.raises(KeyError):
            self._warnings(caplog)
