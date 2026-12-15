###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_deepep_fp8_dispatch``'s torch-only parts, on CPU: the EP amax (also from a rank with no
tokens) and the check that the Primus-Turbo in use has the internals the dispatch calls."""

import sys
import types

import pytest
import torch
import torch.distributed as dist

from primus.backends.megatron.core.extensions.deepep_fp8_dispatch_utils import (
    FP8_DISPATCH_TURBO_KWARGS,
    FP8_DISPATCH_TURBO_SYMBOLS,
    ep_amax,
    local_amax,
    missing_turbo_internals,
    require_turbo_internals,
)


@pytest.fixture
def group(tmp_path):
    """A one-rank gloo group (the world's, when a test already set one up)."""
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    yield dist.new_group(ranks=[0], backend="gloo")
    if created:
        dist.destroy_process_group()


def test_local_amax_is_the_abs_max():
    x = torch.tensor([[1.0, -7.5], [3.0, 2.0]], dtype=torch.bfloat16)
    amax = local_amax(x)
    assert amax.dtype == torch.float32 and amax.shape == (1,)
    assert amax.item() == 7.5


@pytest.mark.parametrize("shape", [(0, 2880), (0,)])
def test_local_amax_of_no_tokens_is_zero(shape):
    """A rank that received no tokens must still reach the all-reduce: aminmax raises on empty input."""
    amax = local_amax(torch.empty(shape, dtype=torch.bfloat16))
    assert amax.dtype == torch.float32 and amax.shape == (1,) and amax.item() == 0.0


def test_ep_amax_all_reduces_even_without_tokens(group, monkeypatch):
    calls = []
    real = dist.all_reduce

    def counting_all_reduce(tensor, *args, **kwargs):
        calls.append(tensor.clone())
        return real(tensor, *args, **kwargs)

    monkeypatch.setattr(dist, "all_reduce", counting_all_reduce)
    assert ep_amax(torch.empty(0, 16, dtype=torch.bfloat16), group).item() == 0.0
    assert ep_amax(torch.full((4, 16), -3.0, dtype=torch.bfloat16), group).item() == 3.0
    assert len(calls) == 2


def _fake_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_missing_turbo_internals_names_missing_modules_symbols_and_keywords(monkeypatch):
    def quantize(x, out_dtype, pad_n=False, k_align=128):  # no amax_partials
        return x

    def dispatch(x, group, handle, **kwargs):  # takes any keyword
        return x

    _fake_module(monkeypatch, "fake_turbo_q", quantize=quantize, dispatch=dispatch)
    missing = missing_turbo_internals(
        {"fake_turbo_q": ("quantize", "dispatch", "permute"), "fake_turbo_absent": ("anything",)},
        {
            ("fake_turbo_q", "quantize"): ("k_align", "amax_partials"),
            ("fake_turbo_q", "dispatch"): ("num_worst_tokens",),
            ("fake_turbo_q", "permute"): ("x",),
        },
    )
    assert missing[0] == "fake_turbo_q.permute"
    assert missing[1].startswith("fake_turbo_absent.anything (ModuleNotFoundError")
    assert missing[2:] == ["fake_turbo_q.quantize(amax_partials=)"]


def test_missing_turbo_internals_reports_a_module_that_fails_to_import(monkeypatch):
    """A Primus-Turbo that raises at import (no GPU visible, say) is reported, not a raw traceback."""

    def find_module_raises(name, *args, **kwargs):
        raise RuntimeError("No HIP GPUs are available")

    monkeypatch.setattr("importlib.import_module", find_module_raises)
    missing = missing_turbo_internals({"fake_turbo_gpu": ("f",)}, {("fake_turbo_gpu", "f"): ("x",)})
    assert missing == ["fake_turbo_gpu.f (RuntimeError: No HIP GPUs are available)"]


def test_require_turbo_internals_names_the_option(monkeypatch):
    _fake_module(monkeypatch, "fake_turbo_empty")
    with pytest.raises(RuntimeError, match=r"turbo_deepep_fp8_dispatch=True .*fake_turbo_empty\.f.*=False"):
        require_turbo_internals("turbo_deepep_fp8_dispatch", {"fake_turbo_empty": ("f",)})
    require_turbo_internals("turbo_deepep_fp8_dispatch", {})


def test_fp8_dispatch_keywords_are_on_listed_symbols():
    for module_name, name in FP8_DISPATCH_TURBO_KWARGS:
        assert name in FP8_DISPATCH_TURBO_SYMBOLS[module_name]
