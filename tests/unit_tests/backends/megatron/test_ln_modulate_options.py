###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
LN-modulate options of the diffusion AdaLN on Primus-Turbo's ``ln_modulate`` op:
``adaln_ln_modulate_strided`` and ``adaln_ln_modulate_single_pass_bwd``.

CPU: both keys are off by default, they need no ``fp6``, the trainer passes them to the model config, the option
bits AdaLN derives from the config, the error on a Primus-Turbo without the op, and the Flux config refusing
the keys where AdaLN's plain ops would ignore them.

GPU: AdaLN's fused LN-modulate with the options against the same op without them (strided chunks bit for bit the
contiguous copies; the single-pass backward's dx bit for bit the two-kernel backward, dscale and dshift within one
bf16 rounding of their regrouped fp32 sums). The kernels themselves are tested in Primus-Turbo.
"""

import inspect
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

nm = pytest.importorskip(
    "primus.backends.megatron.core.models.diffusion.common.normalization",
    reason="needs triton",
)

needs_ln_ops = pytest.mark.skipif(
    nm.turbo_ln_modulate_error() is not None, reason="needs Primus-Turbo's ln_modulate op"
)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

KEYS = ("adaln_ln_modulate_strided", "adaln_ln_modulate_single_pass_bwd")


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
            fp6=None, adaln_ln_modulate_strided=True, adaln_ln_modulate_single_pass_bwd=True
        )
        assert cfg.fp6 is None and cfg.adaln_ln_modulate_strided and cfg.adaln_ln_modulate_single_pass_bwd

    def test_absent_keys_are_off(self):
        assert nm.ln_modulate_opts(SimpleNamespace()) == 0

    def test_trainer_passes_the_keys(self):
        from primus.backends.megatron import flux_pretrain_trainer

        src = inspect.getsource(flux_pretrain_trainer)
        for key in KEYS:
            assert re.search(rf'"{key}":\s*getattr\(\s*params,\s*"{key}",\s*False,?\s*\)', src), key


class TestWithoutTurboOp:
    """The keys run on Primus-Turbo's ln_modulate op only: without it they raise, they do not fall back."""

    def test_the_keys_raise(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        for key in KEYS:
            with pytest.raises(RuntimeError, match=r"Primus-Turbo.*ln_modulate.*unset these keys"):
                nm.ln_modulate_opts(SimpleNamespace(**{key: True}))

    def test_no_key_no_error(self, monkeypatch, recwarn):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no op"))
        assert nm.ln_modulate_opts(SimpleNamespace()) == 0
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
print("OK")
"""
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False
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


class TestFluxRefusals:
    """Keys on a path that never reads them are refused: they would do nothing."""

    @pytest.mark.parametrize("key", KEYS)
    def test_the_fused_path_takes_the_keys(self, key):
        assert getattr(_flux_config(**{key: True}), key)
        assert getattr(_flux_config(**{key: True, "enable_torch_compile": True}), key)

    @pytest.mark.parametrize("key", KEYS)
    def test_plain_ops_refuse_the_key(self, key):
        with pytest.raises(ValueError, match=rf"{key}.*adaln_plain_ops: true.*would do nothing"):
            _flux_config(**{key: True, "adaln_plain_ops": True})

    @pytest.mark.parametrize("key", KEYS)
    def test_the_compile_switch_refuses_the_key(self, key):
        with pytest.raises(ValueError, match=rf"{key}.*torch_compile.fused_ln_modulate: false"):
            _flux_config(
                **{key: True, "enable_torch_compile": True, "torch_compile_fused_ln_modulate": False}
            )

    def test_the_compile_switch_is_not_read_without_compile(self):
        cfg = _flux_config(adaln_ln_modulate_strided=True, torch_compile_fused_ln_modulate=False)
        assert cfg.adaln_ln_modulate_strided

    def test_no_key_no_refusal(self):
        _flux_config(adaln_plain_ops=True)
        _flux_config(enable_torch_compile=True, torch_compile_fused_ln_modulate=False)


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
