###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
LN-modulate options of the diffusion AdaLN on Primus-Turbo's ``ln_modulate`` op:
``adaln_ln_modulate_strided``, ``adaln_ln_modulate_single_pass_bwd`` and ``adaln_ln_modulate_bwd_fused_sum``.

CPU: the keys are off by default, they need no ``fp6``, the option bits AdaLN derives from the config, the errors
on a Primus-Turbo without the op (the keys, the default fused path and the sum pass raise; the plain-ops
settings still build), the Flux config refusing the keys where they would do nothing, the other-pass fallback of
the sum pass and the post-grad pass on a traced graph, and ``enable_primus_turbo: false`` building the plain ops
without the op. The trainer passing the keys to the model config is tested in
``diffusion/training/test_flux_model_creation.py``.

GPU: AdaLN's fused LN-modulate with the options against the same op without them (strided chunks bit for bit the
contiguous copies; the single-pass backward's dx bit for bit the two-kernel backward, dscale and dshift within one
bf16 rounding of their regrouped fp32 sums) and the compiled pass rewriting the add with the same gradients. The
kernels themselves are tested in Primus-Turbo.
"""

import importlib
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

# Only a missing triton skips; a broken Megatron or Primus import is a failure, not a missing dependency.
pytest.importorskip("triton", reason="needs triton")
import primus.backends.megatron.core.models.diffusion.common.normalization as nm  # noqa: E402

needs_ln_ops = pytest.mark.skipif(
    nm.turbo_ln_modulate_error() is not None, reason="needs Primus-Turbo's ln_modulate op"
)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _import_error_without_gpu(*modules):
    """The RuntimeError that importing one of ``modules`` raises on a host without a GPU (apex, through aiter,
    queries the device at import), else None. Probed once, at collection. None on a host with a GPU: a failing
    import there is a regression, and the tests run and fail."""
    if torch.cuda.is_available():
        return None
    for name in modules:
        try:
            importlib.import_module(name)
        except RuntimeError as exc:
            return exc
    return None


# FluxConfig validation imports the diffusion transformer block (apex); the parallel-state fixture imports
# megatron.training (apex).
_FLUX_VALIDATION_ERROR = _import_error_without_gpu(
    "primus.backends.megatron.core.transformer.diffusion_transformer_block"
)
_PARALLEL_STATE_ERROR = _import_error_without_gpu("megatron.training.global_vars")
needs_flux_validation = pytest.mark.skipif(
    _FLUX_VALIDATION_ERROR is not None,
    reason=f"FluxConfig validation imports apex, which needs a GPU: {_FLUX_VALIDATION_ERROR}",
)
needs_parallel_state = pytest.mark.skipif(
    _PARALLEL_STATE_ERROR is not None,
    reason=f"the parallel-state fixture imports apex, which needs a GPU: {_PARALLEL_STATE_ERROR}",
)

KEYS = ("adaln_ln_modulate_strided", "adaln_ln_modulate_single_pass_bwd", "adaln_ln_modulate_bwd_fused_sum")
OPT_KEYS = KEYS[:2]  # the keys that become option bits of the op; the third is an Inductor pass on the second
# what each key needs besides itself (the config refuses the sum key without the single-pass backward)
WITH = {
    "adaln_ln_modulate_strided": {},
    "adaln_ln_modulate_single_pass_bwd": {},
    "adaln_ln_modulate_bwd_fused_sum": {"adaln_ln_modulate_single_pass_bwd": True},
}


def _diffusion_config(**overrides):
    from primus.backends.megatron.core.models.diffusion.common.config import (
        BaseDiffusionConfig,
    )

    defaults = dict(hidden_size=256, num_attention_heads=2, num_layers=1, params_dtype=torch.bfloat16)
    defaults.update(overrides)
    return BaseDiffusionConfig(**defaults)


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults_off(self):
        cfg = _diffusion_config()
        assert not any(getattr(cfg, k) for k in KEYS)
        assert nm.ln_modulate_opts(cfg) == 0

    @needs_ln_ops
    def test_keys_map_to_option_bits(self):
        assert nm.ln_modulate_opts(_diffusion_config(adaln_ln_modulate_strided=True)) == nm.LN_MOD_STRIDED
        assert (
            nm.ln_modulate_opts(_diffusion_config(adaln_ln_modulate_single_pass_bwd=True))
            == nm.LN_MOD_SINGLE_PASS
        )
        both = _diffusion_config(adaln_ln_modulate_strided=True, adaln_ln_modulate_single_pass_bwd=True)
        assert nm.ln_modulate_opts(both) == nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS

    def test_keys_need_no_fp6(self):
        cfg = _diffusion_config(
            fp6=None,
            adaln_ln_modulate_strided=True,
            adaln_ln_modulate_single_pass_bwd=True,
            adaln_ln_modulate_bwd_fused_sum=True,
        )
        assert cfg.fp6 is None and all(getattr(cfg, k) for k in KEYS)

    def test_fused_sum_needs_the_single_pass(self):
        with pytest.raises(ValueError, match="adaln_ln_modulate_single_pass_bwd"):
            _diffusion_config(adaln_ln_modulate_bwd_fused_sum=True)
        assert _diffusion_config(adaln_ln_modulate_bwd_fused_sum=True, adaln_ln_modulate_single_pass_bwd=True)

    def test_absent_keys_are_off(self):
        assert nm.ln_modulate_opts(SimpleNamespace()) == 0

    def test_the_reference_yaml_declares_the_adaln_keys_off(self):
        import pathlib

        import yaml

        import primus

        path = pathlib.Path(primus.__file__).parent / "configs/models/megatron/diffusion/flux_base.yaml"
        declared = yaml.safe_load(path.read_text())
        off = {**dict.fromkeys(KEYS, False), "adaln_plain_ops": False, "adaln_wgrad_main_grad": False}
        for key, value in {**off, "adaln_gemm_backend": "hipblaslt"}.items():
            assert key in declared and declared[key] == value and type(declared[key]) is type(value), key


class TestWithoutTurboOp:
    """The keys run on Primus-Turbo's ln_modulate op only: without it they raise, they do not fall back."""

    def test_the_keys_raise(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        for key in OPT_KEYS:
            with pytest.raises(RuntimeError, match=r"Primus-Turbo.*ln_modulate.*unset these keys"):
                nm.ln_modulate_opts(SimpleNamespace(**{key: True}))

    def test_the_sum_pass_raises(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        with pytest.raises(RuntimeError, match=r"adaln_ln_modulate_bwd_fused_sum.*ln_modulate"):
            nm.install_ln_bwd_sum_pass()

    def test_no_key_no_error(self, monkeypatch, recwarn):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        assert nm.ln_modulate_opts(SimpleNamespace()) == 0
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]

    def test_the_default_fused_path_raises_and_names_the_plain_ops(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        with pytest.raises(RuntimeError) as err:
            nm.fused_ln_modulate_enabled(SimpleNamespace())
        msg = str(err.value)
        assert "Primus-Turbo" in msg and "ln_modulate" in msg and "no op" in msg
        # the compile switch runs Primus's Triton modulate kernels, not the plain ops: it is not the remedy offered
        assert "adaln_plain_ops: true" in msg and "fused_ln_modulate: false" not in msg

    def test_the_plain_ops_settings_need_no_op(self, monkeypatch, recwarn):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        assert nm.fused_ln_modulate_enabled(SimpleNamespace(adaln_plain_ops=True)) is False
        off_under_compile = SimpleNamespace(enable_torch_compile=True, torch_compile_fused_ln_modulate=False)
        assert nm.fused_ln_modulate_enabled(off_under_compile) is False
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]

    def test_the_compile_switch_is_not_read_without_compile(self, monkeypatch):
        # fused_ln_modulate: false does nothing with torch.compile off, so the fused path is still asked for
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        with pytest.raises(RuntimeError, match="ln_modulate"):
            nm.fused_ln_modulate_enabled(SimpleNamespace(torch_compile_fused_ln_modulate=False))

    def test_with_the_op_the_default_is_fused(self, monkeypatch, recwarn):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", None)
        assert nm.fused_ln_modulate_enabled(SimpleNamespace()) is True
        assert nm.fused_ln_modulate_enabled(SimpleNamespace(adaln_plain_ops=True)) is False
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


# Primus-Turbo's import raises RuntimeError on a host without a GPU; this finder stands in for that.
_TURBO_IMPORT_RAISES = """
class _TurboRaises:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "primus_turbo":
            raise RuntimeError("Unable to detect a ROCm GPU architecture (stand-in for a host without a GPU)")
"""


class TestImportWithoutGpu:
    """Primus-Turbo is imported when AdaLN first needs its ln_modulate op, not when the diffusion configs import
    the normalization module: a host without a GPU builds the configs."""

    def test_the_configs_import_and_build_when_turbo_raises(self):
        code = (
            _TURBO_IMPORT_RAISES
            + """
import sys

sys.meta_path.insert(0, _TurboRaises())
import torch
from types import SimpleNamespace
from primus.backends.megatron.core.models.diffusion.common import normalization as nm
from primus.backends.megatron.core.models.diffusion.common.config import BaseDiffusionConfig
from primus.backends.megatron.core.models.diffusion.wan.config import WanConfig

BaseDiffusionConfig(
    hidden_size=256,
    num_attention_heads=2,
    num_layers=1,
    fp6="mxfp6",
    transformer_impl="local",
    params_dtype=torch.bfloat16,
)
WanConfig(hidden_size=256, num_attention_heads=2, num_dit_layers=1, ffn_hidden_size=512)
assert nm.ln_modulate_opts(SimpleNamespace()) == 0
try:
    nm.ln_modulate_opts(SimpleNamespace(adaln_ln_modulate_strided=True))
except RuntimeError as err:
    assert "Unable to detect a ROCm GPU architecture" in str(err) and "unset these keys" in str(err)
else:
    raise AssertionError("the key did not raise")
assert nm.fused_ln_modulate_enabled(SimpleNamespace(adaln_plain_ops=True)) is False
try:
    nm.fused_ln_modulate_enabled(SimpleNamespace())
except RuntimeError as err:
    assert "Unable to detect a ROCm GPU architecture" in str(err) and "adaln_plain_ops: true" in str(err)
else:
    raise AssertionError("the fused path did not raise")
print("OK")
"""
        )
        # the child finds Megatron-LM where this process does (the unit-test conftest adds it to sys.path)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600, check=False
        )
        assert done.returncode == 0 and "OK" in done.stdout, done.stderr[-3000:]

    @pytest.fixture
    def unchecked(self, monkeypatch):
        """A module whose Primus-Turbo check has not run, with every cached Primus-Turbo module out of the way."""
        for name in [n for n in sys.modules if n.split(".")[0] == "primus_turbo"]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", nm._UNCHECKED)

    def test_a_failing_import_is_kept_named_and_not_repeated(self, unchecked, monkeypatch):
        calls = []

        class Raises:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "primus_turbo":
                    calls.append(name)
                    raise RuntimeError("no GPU here")

        monkeypatch.setattr(sys, "meta_path", [Raises(), *sys.meta_path])
        with pytest.raises(RuntimeError, match=r"ln_modulate.*no GPU here.*do without") as err:
            nm.require_turbo_ln_modulate("a setting", "do without")
        assert isinstance(err.value.__cause__, RuntimeError)
        n_calls = len(calls)
        assert n_calls
        with pytest.raises(RuntimeError, match="no GPU here"):
            nm.require_turbo_ln_modulate("a setting", "do without")
        assert len(calls) == n_calls

    @pytest.mark.parametrize("bits,ok", [((1, 2), True), ((1, 4), False)])
    def test_the_option_bits_are_the_ones_it_passes(self, unchecked, monkeypatch, bits, ok):
        fake = SimpleNamespace(LN_MODULATE_STRIDED=bits[0], LN_MODULATE_SINGLE_PASS=bits[1])
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops.normalization", fake)
        if ok:
            assert nm.turbo_ln_modulate_error() is None
        else:
            with pytest.raises(RuntimeError, match="option bits"):
                nm.require_turbo_ln_modulate("a setting", "do without")


@needs_parallel_state
class TestAdaLNWithoutTurboOp:
    """The modules raise when they are built, before any forward."""

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @staticmethod
    def _config(**attrs):
        cfg = _diffusion_config(use_cpu_initialization=True)
        for k, v in attrs.items():  # FluxConfig fields that BaseDiffusionConfig does not have
            setattr(cfg, k, v)
        return cfg

    def test_adaln_raises(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        with pytest.raises(RuntimeError, match="adaln_plain_ops: true"):
            nm.AdaLN(self._config(), n_adaln_chunks=3)

    def test_adaln_continuous_raises(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        with pytest.raises(RuntimeError, match="adaln_plain_ops: true"):
            nm.AdaLNContinuous(self._config(), conditioning_embedding_dim=256)

    def test_plain_ops_build_and_stay_plain(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        cfg = self._config(adaln_plain_ops=True)
        assert nm.AdaLN(cfg, n_adaln_chunks=3).use_fused_ln_modulate is False
        assert nm.AdaLNContinuous(cfg, conditioning_embedding_dim=256).use_fused_ln_modulate is False

    def test_the_compile_switch_builds_plain(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        cfg = self._config(enable_torch_compile=True, torch_compile_fused_ln_modulate=False)
        assert nm.AdaLN(cfg, n_adaln_chunks=3).use_fused_ln_modulate is False

    @needs_ln_ops
    def test_with_the_op_adaln_is_fused(self):
        assert nm.AdaLN(self._config(), n_adaln_chunks=3).use_fused_ln_modulate is True

    @needs_flux_validation
    def test_turbo_off_builds_the_plain_ops_without_asking_for_the_op(self, monkeypatch):
        _no_turbo_probe(monkeypatch)
        cfg = _flux_config(enable_primus_turbo=False, use_cpu_initialization=True)
        for module in (
            nm.AdaLN(cfg, n_adaln_chunks=3),
            nm.AdaLNContinuous(cfg, conditioning_embedding_dim=256),
        ):
            assert module._adaln_plain_ops is True and module.use_fused_ln_modulate is False

    @needs_flux_validation
    @pytest.mark.parametrize("turbo", [True, None])
    def test_turbo_on_or_unset_still_raises_without_the_op(self, monkeypatch, turbo):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        cfg = _flux_config(enable_primus_turbo=turbo, use_cpu_initialization=True)
        with pytest.raises(RuntimeError, match="adaln_plain_ops: true"):
            nm.AdaLN(cfg, n_adaln_chunks=3)
        with pytest.raises(RuntimeError, match="adaln_plain_ops: true"):
            nm.AdaLNContinuous(cfg, conditioning_embedding_dim=256)


def _flux_config(**overrides):
    from primus.backends.megatron.core.models.diffusion.flux.config import FluxConfig

    defaults = dict(
        num_joint_layers=1,
        num_single_layers=1,
        hidden_size=256,
        num_attention_heads=2,
        ffn_hidden_size=512,
        transformer_impl="local",
        params_dtype=torch.bfloat16,
    )
    defaults.update(overrides)
    return FluxConfig(**defaults)


def _no_turbo_probe(monkeypatch):
    """Primus-Turbo's ln_modulate op is not asked for at all: its check fails the test when it runs."""
    monkeypatch.setattr(
        nm, "turbo_ln_modulate_error", lambda: pytest.fail("Primus-Turbo's ln_modulate op was asked for")
    )


@pytest.fixture
def warned(monkeypatch):
    """The rank-0 warnings the Flux config logs."""
    import primus.core.utils.module_utils as module_utils

    seen = []
    monkeypatch.setattr(module_utils, "warning_rank_0", lambda msg, *args, **kwargs: seen.append(msg))
    return seen


@needs_flux_validation
class TestFluxTurboOff:
    """``enable_primus_turbo: false`` runs AdaLN's plain ops as ``adaln_plain_ops: true`` does: the config needs no
    ln_modulate op (Primus-Turbo's check does not run) and warns once. With it true or not given, the requirement
    stays."""

    def test_the_plain_ops_are_selected_without_asking_for_the_op(self, monkeypatch, warned):
        _no_turbo_probe(monkeypatch)
        cfg = _flux_config(enable_primus_turbo=False)
        assert cfg.adaln_plain_ops is True
        assert nm.fused_ln_modulate_enabled(cfg) is False
        assert nm.ln_modulate_opts(cfg) == 0

    def test_one_warning_names_the_key_the_override_and_the_silencer(self, warned):
        _flux_config(enable_primus_turbo=False)
        assert len(warned) == 1
        # adaln_plain_ops is overridden whatever it was given as: an explicit false is no way to keep the fused op
        assert "enable_primus_turbo: false" in warned[0] and "adaln_plain_ops is set to true" in warned[0]
        assert "enable_primus_turbo: true" in warned[0] and "adaln_plain_ops: true to silence" in warned[0]

    def test_an_explicit_adaln_plain_ops_false_is_overridden(self, warned):
        cfg = _flux_config(enable_primus_turbo=False, adaln_plain_ops=False)
        assert cfg.adaln_plain_ops is True and len(warned) == 1

    def test_adaln_plain_ops_true_silences_the_warning(self, monkeypatch, warned):
        _no_turbo_probe(monkeypatch)
        cfg = _flux_config(enable_primus_turbo=False, adaln_plain_ops=True)
        assert cfg.adaln_plain_ops is True and nm.fused_ln_modulate_enabled(cfg) is False
        assert warned == []

    @pytest.mark.parametrize("turbo", [True, None])
    def test_turbo_on_or_unset_keeps_the_requirement(self, monkeypatch, warned, turbo):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        cfg = _flux_config(enable_primus_turbo=turbo)
        assert cfg.adaln_plain_ops is False and warned == []
        with pytest.raises(RuntimeError, match=r"Primus-Turbo.*ln_modulate.*adaln_plain_ops: true"):
            nm.fused_ln_modulate_enabled(cfg)

    @pytest.mark.parametrize("key", KEYS)
    def test_the_keys_are_refused_with_turbo_off(self, warned, key):
        given = {key: True, **WITH[key], "enable_primus_turbo": False, "enable_torch_compile": True}
        with pytest.raises(ValueError, match=rf"{key}.*enable_primus_turbo: false.*would do nothing") as err:
            _flux_config(**given)
        # alone it is the one setting named: adaln_plain_ops, which it sets itself, is not what the user gave
        assert "which enable_primus_turbo: false turns off" in str(err.value)
        assert "adaln_plain_ops" not in str(err.value) and warned == []

    @pytest.mark.parametrize("key", KEYS)
    def test_the_refusal_names_every_setting_that_applies_and_its_fix_works(self, warned, key):
        """With the plain ops and Turbo off both set, ``enable_primus_turbo: true`` alone is refused again: the
        message names both fixes, and following it builds."""
        given = {key: True, **WITH[key], "enable_torch_compile": True}
        with pytest.raises(ValueError) as err:
            _flux_config(**given, enable_primus_turbo=False, adaln_plain_ops=True)
        msg = str(err.value)
        assert "enable_primus_turbo: false and adaln_plain_ops: true turn off" in msg
        assert "set enable_primus_turbo: true and adaln_plain_ops: false." in msg
        assert getattr(_flux_config(**given, enable_primus_turbo=True, adaln_plain_ops=False), key)

    def test_the_refusal_names_the_compile_switch_too(self, warned):
        with pytest.raises(ValueError) as err:
            _flux_config(
                adaln_ln_modulate_strided=True,
                enable_primus_turbo=False,
                enable_torch_compile=True,
                torch_compile_fused_ln_modulate=False,
            )
        msg = str(err.value)
        assert "enable_primus_turbo: false and torch_compile.fused_ln_modulate: false turn off" in msg
        assert "enable_primus_turbo: true and torch_compile.fused_ln_modulate: true." in msg

    def test_the_turbo_gemm_backend_is_refused_with_turbo_off(self, warned):
        with pytest.raises(ValueError) as err:
            _flux_config(enable_primus_turbo=False, adaln_gemm_backend="turbo")
        msg = str(err.value)
        assert "adaln_gemm_backend: turbo" in msg and "enable_primus_turbo: false" in msg
        # the way out, both ways
        assert "adaln_gemm_backend: hipblaslt" in msg and "enable_primus_turbo: true" in msg
        assert warned == []  # refused before the plain ops are selected

    @pytest.mark.parametrize("turbo", [True, None])
    def test_the_turbo_gemm_backend_stays_valid_with_turbo_on_or_unset(self, turbo):
        cfg = _flux_config(enable_primus_turbo=turbo, adaln_gemm_backend="turbo")
        assert cfg.adaln_gemm_backend == "turbo" and cfg.adaln_plain_ops is False

    def test_the_torch_gemm_backend_and_the_wgrad_key_are_not_refused_with_turbo_off(self, warned):
        """``adaln_wgrad_main_grad`` on ``hipblaslt`` adds into ``main_grad`` on torch: no Turbo op to refuse."""
        cfg = _flux_config(enable_primus_turbo=False, adaln_wgrad_main_grad=True)
        assert cfg.adaln_gemm_backend == "hipblaslt" and cfg.adaln_wgrad_main_grad and cfg.adaln_plain_ops
        assert len(warned) == 1

    @pytest.mark.parametrize("key", KEYS)
    def test_the_keys_stay_valid_with_turbo_on(self, key):
        cfg = _flux_config(
            **{key: True, **WITH[key], "enable_primus_turbo": True, "enable_torch_compile": True}
        )
        assert getattr(cfg, key) and cfg.adaln_plain_ops is False


@needs_flux_validation
class TestFluxRefusals:
    """Keys on a path that never reads them are refused: they would do nothing."""

    @pytest.mark.parametrize("key", KEYS)
    def test_the_fused_path_takes_the_keys(self, key):
        assert getattr(_flux_config(**{key: True, **WITH[key], "enable_torch_compile": True}), key)

    @pytest.mark.parametrize("key", KEYS)
    def test_plain_ops_refuse_the_key(self, key):
        with pytest.raises(ValueError, match=rf"{key}.*adaln_plain_ops: true.*would do nothing"):
            _flux_config(**{key: True, **WITH[key], "adaln_plain_ops": True, "enable_torch_compile": True})

    @pytest.mark.parametrize("key", KEYS)
    def test_the_compile_switch_refuses_the_key(self, key):
        with pytest.raises(ValueError, match=rf"{key}.*torch_compile.fused_ln_modulate: false"):
            _flux_config(
                **{
                    key: True,
                    **WITH[key],
                    "enable_torch_compile": True,
                    "torch_compile_fused_ln_modulate": False,
                }
            )

    def test_the_compile_switch_is_not_read_without_compile(self):
        cfg = _flux_config(adaln_ln_modulate_strided=True, torch_compile_fused_ln_modulate=False)
        assert cfg.adaln_ln_modulate_strided

    def test_the_sum_key_needs_the_single_pass(self):
        with pytest.raises(ValueError, match="adaln_ln_modulate_single_pass_bwd"):
            _flux_config(adaln_ln_modulate_bwd_fused_sum=True, enable_torch_compile=True)

    def test_the_sum_key_needs_torch_compile(self):
        on = dict(adaln_ln_modulate_single_pass_bwd=True, adaln_ln_modulate_bwd_fused_sum=True)
        with pytest.raises(ValueError, match=r"adaln_ln_modulate_bwd_fused_sum.*without torch.compile"):
            _flux_config(**on)
        assert _flux_config(enable_torch_compile=True, **on).adaln_ln_modulate_bwd_fused_sum

    def test_the_sum_key_refuses_triton_ops(self):
        on = dict(
            adaln_ln_modulate_single_pass_bwd=True,
            adaln_ln_modulate_bwd_fused_sum=True,
            enable_torch_compile=True,
        )
        with pytest.raises(ValueError, match=r"adaln_ln_modulate_bwd_fused_sum.*use_triton_ops: true"):
            _flux_config(use_triton_ops=True, **on)
        assert _flux_config(use_triton_ops=False, **on).adaln_ln_modulate_bwd_fused_sum

    def test_the_sum_key_refuses_double_stack_with_transformer_engine(self):
        on = dict(
            adaln_ln_modulate_single_pass_bwd=True,
            adaln_ln_modulate_bwd_fused_sum=True,
            enable_torch_compile=True,
        )
        te = dict(transformer_impl="transformer_engine", **on)
        with pytest.raises(
            ValueError, match=r"adaln_ln_modulate_bwd_fused_sum.*double_stack.*double blocks only"
        ):
            _flux_config(torch_compile_strategy="double_stack", **te)
        # every other strategy compiles the single blocks, and the local spec runs double_stack as per_block
        for strategy in ("per_block", "whole_model", "single_stack", "stack", "full_dit"):
            assert _flux_config(
                torch_compile_strategy=strategy, **te
            ).adaln_ln_modulate_bwd_fused_sum, strategy
        assert _flux_config(torch_compile_strategy="double_stack", **on).adaln_ln_modulate_bwd_fused_sum

    def test_double_stack_needs_no_refusal_without_the_sum_key(self):
        cfg = _flux_config(
            transformer_impl="transformer_engine",
            torch_compile_strategy="double_stack",
            enable_torch_compile=True,
            adaln_ln_modulate_single_pass_bwd=True,
        )
        assert cfg.adaln_ln_modulate_single_pass_bwd

    def test_no_key_no_refusal(self):
        _flux_config(adaln_plain_ops=True)
        _flux_config(enable_torch_compile=True, torch_compile_fused_ln_modulate=False)


class TestOtherPostGradPass:
    def test_another_post_grad_pass_is_kept(self, monkeypatch):
        import torch._inductor.config as inductor_config

        monkeypatch.setattr(
            nm, "_turbo_ln_mod_error", None
        )  # the op check passes; the other pass is the case
        other = object()
        monkeypatch.setattr(inductor_config, "post_grad_custom_post_pass", other)
        with pytest.warns(UserWarning, match="not replacing it"):
            nm.install_ln_bwd_sum_pass()
        assert inductor_config.post_grad_custom_post_pass is other


@needs_ln_ops
class TestSumPass:
    def _graph(self, opts, extra_user=False, dtype=torch.float32, x_dtype=torch.float32, b_dtype=None):
        """A post-grad-like graph: backward(add(a, b), x, mean, rstd, scale, opts); the add and a are ``dtype``,
        b is ``b_dtype`` (``dtype``), x is ``x_dtype``."""
        import torch.fx as fx

        g = fx.Graph()
        a, b, x, mean, rstd, scale = (g.placeholder(n) for n in ("a", "b", "x", "mean", "rstd", "scale"))
        dtypes = dict(a=dtype, b=b_dtype or dtype, x=x_dtype)
        for n in (a, b, x):
            n.meta["val"] = torch.empty(4, 2, 8, dtype=dtypes[n.name])
        add = g.call_function(torch.ops.aten.add.Tensor, (a, b))
        add.meta["val"] = torch.empty(4, 2, 8, dtype=dtype)
        bwd = g.call_function(
            torch.ops.primus_turbo.ln_modulate_backward.default, (add, x, mean, rstd, scale, opts)
        )
        outs = [bwd]
        if extra_user:
            outs.append(g.call_function(torch.ops.aten.neg.default, (add,)))
        g.output(tuple(outs))
        return g

    def test_rewrites_the_single_pass_backward(self):
        g = self._graph(nm.LN_MOD_SINGLE_PASS)
        assert nm._ln_bwd_sum_pass_impl(g) == 1
        targets = [n.target for n in g.nodes if n.op == "call_function"]
        assert torch.ops.primus_turbo.ln_modulate_backward2.default in targets
        assert torch.ops.aten.add.Tensor not in targets

    def test_leaves_the_two_kernel_backward(self):
        assert nm._ln_bwd_sum_pass_impl(self._graph(0)) == 0

    def test_leaves_an_add_with_another_user(self):
        assert nm._ln_bwd_sum_pass_impl(self._graph(nm.LN_MOD_SINGLE_PASS, extra_user=True)) == 0

    def test_rewrites_a_bf16_sum_into_a_bf16_x(self):
        g = self._graph(nm.LN_MOD_SINGLE_PASS, dtype=torch.bfloat16, x_dtype=torch.bfloat16)
        assert nm._ln_bwd_sum_pass_impl(g) == 1

    def test_leaves_a_sum_that_is_not_in_the_dtype_of_x(self):
        # fp32 gradients into a bf16 x: the separate add stays fp32, the kernel would round the sum to bf16, so the
        # gradients would not be bit-identical
        g = self._graph(nm.LN_MOD_SINGLE_PASS, dtype=torch.float32, x_dtype=torch.bfloat16)
        assert nm._ln_bwd_sum_pass_impl(g) == 0
        assert torch.ops.aten.add.Tensor in [n.target for n in g.nodes if n.op == "call_function"]

    def test_leaves_operands_that_are_not_in_the_dtype_of_the_sum(self):
        g = self._graph(
            nm.LN_MOD_SINGLE_PASS, dtype=torch.float32, x_dtype=torch.float32, b_dtype=torch.bfloat16
        )
        assert nm._ln_bwd_sum_pass_impl(g) == 0


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

S, B, H = 256, 32, 3072
EPS = 1e-6


def _rnd(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).cuda()


def _ln(opts, chunks=6, seed=0, s=S):
    """Forward + backward through AdaLN's fused LN-modulate (the opaque ops) with scale / shift chunks of one
    modulation output, as AdaLN hands them over."""
    x = (_rnd(s, B, H, seed=seed, scale=2.0) + 0.5).requires_grad_(True)
    mod = _rnd(B, chunks * H, seed=seed + 1, scale=0.3).requires_grad_(True)
    parts = mod.chunk(chunks, dim=-1)
    out = nm._fused_eager_ln_modulate(SimpleNamespace(eps=EPS), x, parts[1], parts[0], False, opts)
    out.backward(_rnd(s, B, H, seed=seed + 2))
    dmod = mod.grad.view(B, chunks, H)
    return out.detach(), x.grad, dmod[:, 1], dmod[:, 0]


@needs_gpu
@needs_ln_ops
class TestLnModulateGPU:
    @pytest.mark.parametrize("chunks,s", [(6, 256), (3, 512)])
    def test_strided_is_bitwise_the_copies(self, chunks, s):
        for a, b in zip(_ln(0, chunks, s=s), _ln(nm.LN_MOD_STRIDED, chunks, s=s)):
            assert torch.equal(a, b)

    def test_single_pass_against_two_kernels(self):
        opts = nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS
        ref = _ln(0, seed=10)
        got = _ln(opts, seed=10)
        for name, a, b in zip(("out", "dx", "dscale", "dshift"), got, ref):
            if name in ("dscale", "dshift"):  # fp32 partial sums regrouped: within one bf16 rounding
                torch.testing.assert_close(a.float(), b.float(), rtol=1e-2, atol=1e-2)
            else:
                assert torch.equal(a, b), name

    @pytest.mark.parametrize("triton_ops", [False, True], ids=["opaque_ops", "triton_ops"])
    def test_compiled_pass_rewrites_with_the_same_gradients(self, monkeypatch, triton_ops):
        """With the opaque ops the pass rewrites the add once; with ``use_triton_ops`` Inductor traces through the
        ``triton_op`` pair, the pass finds no ``ln_modulate_backward`` to rewrite (the config refuses the key
        there) and the gradients stay what they were."""
        import torch._inductor.config as inductor_config

        # Both compiles for real: Inductor's FX-graph cache could serve the second from an earlier process (the
        # pass's uuid is a hash of normalization.py), and the pass would then never run.
        monkeypatch.setattr(inductor_config, "force_disable_caches", True)
        opts = nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS
        x0 = _rnd(512, B, H, seed=30)
        mod0 = _rnd(B, 3 * H, seed=31, scale=0.3)
        # Two consumers whose input gradients are bf16 GEMM outputs, as the single block's attention and MLP.
        w1, w2 = _rnd(H, 64, seed=32, scale=H**-0.5), _rnd(H, 64, seed=33, scale=H**-0.5)
        ga, gb = _rnd(512, B, 64, seed=34), _rnd(512, B, 64, seed=35)

        def f(x, mod):
            parts = mod.chunk(3, dim=-1)
            y = nm._fused_eager_ln_modulate(SimpleNamespace(eps=EPS), x, parts[1], parts[0], triton_ops, opts)
            return y @ w1, y @ w2

        def run():
            torch._dynamo.reset()
            x, mod = x0.clone().requires_grad_(True), mod0.clone().requires_grad_(True)
            a, b = torch.compile(f)(x, mod)
            torch.autograd.backward([a, b], [ga, gb])
            return x.grad, mod.grad

        want = run()
        counts = []
        impl = nm._ln_bwd_sum_pass_impl
        monkeypatch.setattr(nm, "_ln_bwd_sum_pass_impl", lambda g: counts.append(impl(g)) or counts[-1])
        monkeypatch.setattr(inductor_config, "post_grad_custom_post_pass", None)
        nm.install_ln_bwd_sum_pass()
        try:
            got = run()
        finally:
            inductor_config.post_grad_custom_post_pass = None
            torch._dynamo.reset()
        assert counts and sum(counts) == (0 if triton_ops else 1)
        for a, b in zip(got, want):
            assert torch.equal(a, b)
