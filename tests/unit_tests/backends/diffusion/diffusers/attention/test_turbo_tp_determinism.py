###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``deterministic`` reaches the Turbo kernel, and under TP a call the kernel cannot serve runs torch SDPA (CPU, fake
``primus_turbo``).

TP does not require ``deterministic: true`` ; the key stays an optional, documented switch.

* ``deterministic: true`` reaches ``flash_attn_func(..., deterministic=True)`` through the diffusers-backend override and
  through ``TurboProcessor`` (a spy stands in for Turbo, which cannot import on CPU).
* Under ``parallelism.tp_size > 1`` a call the Turbo kernel cannot serve (mask, GQA, dtype, CP without a CP kernel) falls
  back to torch SDPA as it does without TP: each rank computes its own heads, so no peer depends on another's kernel.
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

    def __init__(self, heads=2, dtype=torch.bfloat16):
        self.dtype = dtype
        self.shape = (1, 4, heads, 8)


@pytest.fixture(autouse=True)
def _own_warn_once_state(monkeypatch):
    """The warn-once set is process-wide: a fallback warning these tests trigger must not hide the one another test asserts."""
    monkeypatch.setattr(db, "_warned", set())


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


def test_a_masked_call_runs_torch_sdpa_under_tp_and_its_gradients_flow(tp_on):
    """A call the kernel cannot serve is not refused under TP: it runs torch SDPA, forward and backward."""
    import torch.nn.functional as F

    q, k, v = (torch.randn(1, 4, 2, 8, requires_grad=True) for _ in range(3))
    mask = torch.tensor([[True, True, True, False]])  # key-padding mask [B, S]
    out = _override(True)(q, k, v, attn_mask=mask)
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask[:, None, None, :]
    ).transpose(1, 2)
    torch.testing.assert_close(out, ref)
    out.sum().backward()
    assert all(t.grad is not None for t in (q, k, v))


def test_the_processor_falls_back_to_sdpa_with_or_without_tp(tp_on):
    q = torch.randn(1, 4, 2, 8, requires_grad=True)  # CPU input: the kernel cannot serve it
    assert turbo.TurboProcessor("flash", True)(q, q, q).shape == q.shape
    state.set_parallel_mesh(None)
    assert turbo.TurboProcessor("flash", True)(q, q, q).shape == q.shape


def test_unmasked_supported_call_still_runs_under_tp(spy, tp_on):
    x = FakeCuda()
    assert _override(True)(x, x, x) == "turbo"
    assert turbo.TurboProcessor("flash", True)(x, x, x) == "turbo"
