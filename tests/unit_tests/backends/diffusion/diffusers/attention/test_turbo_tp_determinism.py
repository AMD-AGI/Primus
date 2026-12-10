###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``deterministic`` reaches the Turbo kernel; under TP a fallback from the Turbo kernel raises (CPU, fake ``primus_turbo``).

TP does not require ``deterministic: true`` ; the key stays an optional, documented switch.

* ``deterministic: true`` reaches ``flash_attn_func(..., deterministic=True)`` through the diffusers-backend override and
  through ``TurboProcessor`` (a spy stands in for Turbo, which cannot import on CPU).
* Under ``parallelism.tp_size > 1`` a call the Turbo kernel cannot serve (mask, GQA, dtype, CP without a CP kernel)
  raises instead of falling back from the Turbo kernel; without TP it still falls back.
"""

import sys
import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from primus.backends.diffusion.diffusers.attention import turbo  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import state  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.mesh import (  # noqa: E402
    ParallelDims,
    ParallelMesh,
)


class FakeCuda:
    """A tensor stand-in that claims to be on a GPU (the processor checks ``is_cuda``)."""

    is_cuda = True

    def __init__(self, heads=2, dtype=torch.bfloat16, requires_grad=True):
        self.dtype = dtype
        self.requires_grad = requires_grad
        self.shape = (1, 4, heads, 8)


@pytest.fixture
def spy(monkeypatch):
    calls = []

    def flash_attn_func(q, k, v, softmax_scale=None, causal=False, deterministic=False, **kw):
        calls.append({"deterministic": deterministic, "causal": causal})
        return "turbo"

    ops = types.ModuleType("primus_turbo.pytorch.ops")
    ops.flash_attn_func = flash_attn_func
    for name in ("primus_turbo", "primus_turbo.pytorch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", ops)
    return calls


@pytest.fixture
def tp_on():
    state.set_parallel_mesh(ParallelMesh(ParallelDims(dp_shard=1, tp=2), None))
    yield
    state.set_parallel_mesh(None)


def _orig(*a, **k):
    return "orig"


def _override(deterministic):
    return db.make_override(
        _orig,
        "flash",
        True,
        kernel=db._flash_kernel(deterministic),
        override_name="t",
        log_prefix="[t]",
        unsupported=db._unsupported_shape,
    )


@pytest.mark.parametrize("deterministic", [True, False])
def test_override_kernel_passes_deterministic_to_flash_attn_func(spy, deterministic):
    x = FakeCuda()
    assert _override(deterministic)(x, x, x) == "turbo"
    assert spy == [{"deterministic": deterministic, "causal": False}]


@pytest.mark.parametrize("deterministic", [True, False])
def test_turbo_processor_passes_deterministic_to_flash_attn_func(spy, deterministic):
    x = FakeCuda()
    assert turbo.TurboProcessor("flash", deterministic)(x, x, x) == "turbo"
    assert spy == [{"deterministic": deterministic, "causal": False}]


def test_processor_factory_reads_the_yaml_option(spy, clean_options):
    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    clean_options.load({"primus_diffusion_attention": {"backend": "flash", "deterministic": True}})
    x = FakeCuda()
    assert turbo._factory("flash")()(x, x, x) == "turbo"
    assert spy[-1]["deterministic"] is True


def test_installed_override_reaches_the_kernel_with_deterministic(spy, monkeypatch):
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    monkeypatch.setattr(db, "_cp_kernel_if_available", lambda fp8, det: None)
    try:
        assert db.install_turbo_attention("flash", deterministic=True, configured_backend="flash")
        fn = _AttentionBackendRegistry._backends[AttentionBackendName.FLASH]
        x = FakeCuda()
        assert fn(x, x, x) == "turbo"
        assert spy == [{"deterministic": True, "causal": False}]
    finally:
        db.uninstall_turbo_attention()


MASK = torch.zeros(1)


def test_override_mask_raises_under_tp_and_falls_back_without(tp_on):
    fn = _override(True)
    x = FakeCuda()
    with pytest.raises(RuntimeError, match="fall back from the Turbo kernel because an additive attn_mask"):
        fn(x, x, x, attn_mask=MASK)
    state.set_parallel_mesh(None)
    assert fn(x, x, x, attn_mask=MASK) == "orig"


def test_override_gqa_dtype_and_cp_raise_under_tp(tp_on):
    fn = _override(True)
    q = FakeCuda(heads=4)
    kv = FakeCuda(heads=2)
    with pytest.raises(RuntimeError, match="grouped-query"):
        fn(q, kv, kv)
    f32 = FakeCuda(dtype=torch.float32)
    with pytest.raises(RuntimeError, match="dtype"):
        fn(f32, f32, f32)
    x = FakeCuda()
    with pytest.raises(RuntimeError, match="context parallelism"):
        fn(x, x, x, _parallel_config=object())  # no CP kernel


def test_processor_mask_and_cpu_raise_under_tp(tp_on):
    x = FakeCuda()
    with pytest.raises(RuntimeError, match="attention mask"):
        turbo.TurboProcessor("flash", True)(x, x, x, attn_mask=MASK)
    q = torch.randn(1, 4, 2, 8, requires_grad=True)
    with pytest.raises(RuntimeError, match="not on a GPU"):
        turbo.TurboProcessor("flash", True)(q, q, q)


def test_processor_falls_back_to_sdpa_without_tp():
    q = torch.randn(1, 4, 2, 8, requires_grad=True)
    assert turbo.TurboProcessor("flash", True)(q, q, q).shape == q.shape


def test_unmasked_supported_call_still_runs_under_tp(spy, tp_on):
    x = FakeCuda()
    assert _override(True)(x, x, x) == "turbo"
    assert turbo.TurboProcessor("flash", True)(x, x, x) == "turbo"


def test_no_grad_fallback_does_not_raise_under_tp(tp_on):
    """Validation sampling under TP: no backward, so the fallback is allowed (grad disabled, or inputs without grad)."""
    fn = _override(True)
    x = FakeCuda()
    with torch.no_grad():
        assert fn(x, x, x, attn_mask=MASK) == "orig"
    nograd = FakeCuda(requires_grad=False)
    assert fn(nograd, nograd, nograd, attn_mask=MASK) == "orig"
    with pytest.raises(RuntimeError, match="fall back from the Turbo kernel"):
        fn(x, x, x, attn_mask=MASK)  # gradients are computed: still refused


def test_turbo_processor_no_grad_fallback_does_not_raise_under_tp(tp_on):
    proc = turbo.TurboProcessor("flash", True)
    q = torch.zeros(1, 4, 2, 8)  # CPU input: the processor falls back
    with pytest.raises(RuntimeError, match="TurboProcessor"):
        proc(q.requires_grad_(), q, q)
    with torch.no_grad():
        assert proc(q, q, q).shape == q.shape
