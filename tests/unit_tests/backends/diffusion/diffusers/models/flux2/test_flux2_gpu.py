###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FLUX.2 on a GPU (skipped without one): the refusal of a ``compute_log_probs`` backward that starts outside autocast.

The refusal is a tensor hook on the result, and the backward of a graph of device ops runs on an autograd device thread, not
on the caller's. The CPU tests of ``test_flux2.py`` run the whole backward on the caller's thread, so they cannot show that the
autocast state of the backward is what the hook reads on a device thread."""

import contextlib
import threading

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from primus.backends.diffusion.diffusers.attention import cp as cp_lib  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux2 import (  # noqa: E402
    test_flux2 as flux2_tests,
)


def _autocast(on):
    return torch.autocast("cuda", dtype=torch.bfloat16) if on else contextlib.nullcontext()


@pytest.mark.parametrize("call_inside", [False, True])
@pytest.mark.parametrize("backward_inside", [False, True])
def test_a_tensor_hook_reads_the_autocast_state_of_the_backward_on_the_autograd_device_thread(
    call_inside, backward_inside
):
    x = torch.ones(2, 1, device="cuda", requires_grad=True)
    with _autocast(call_inside):
        y = x * 2
    seen, caller = [], threading.get_ident()
    y.register_hook(
        lambda _grad: seen.append((torch.is_autocast_enabled("cuda"), threading.get_ident() != caller))
    )
    with _autocast(backward_inside):
        y.sum().backward()
    assert seen == [(backward_inside, True)]  # the state of the backward, on a thread other than the caller's


class _LogProbSampler:
    """Its replay hangs off one parameter on the device, so the result has a graph of device ops."""

    def __init__(self):
        self.weight = torch.nn.Parameter(torch.ones(2, 1, device="cuda"))

    def replay_log_probs(self, predict, trajectory, conditioning, **kwargs):
        return self.weight * 2


def _engine(fresh_options, monkeypatch):
    """FLUX.2 with fp32 block parameters on the native sdpa backend and bf16 autocast, context parallelism answered as 2."""
    flux2_tests._cp_options(fresh_options, "sdpa")
    monkeypatch.setattr(cp_lib, "cp_degrees", lambda: (2, 1))
    monkeypatch.setattr(cp_lib, "enable_context_parallel", lambda m, u, r: m)
    eng = DiffusersEngine(
        flux2_tests.tiny(),
        EngineConfig(lr=1e-3, device="cuda", autocast_dtype=torch.bfloat16),
        sampler=_LogProbSampler(),
    )
    eng.initialize()
    return eng


@pytest.mark.parametrize("call_inside", [False, True])
def test_compute_log_probs_refuses_a_backward_outside_autocast_on_a_gpu(
    fresh_options, monkeypatch, call_inside
):
    eng = _engine(fresh_options, monkeypatch)
    with _autocast(call_inside):
        log_probs = eng.compute_log_probs(None, {})
    with pytest.raises(ValueError, match=flux2_tests._REFUSAL):
        log_probs.sum().backward()
    assert eng.sampler.weight.grad is None


def test_compute_log_probs_passes_a_backward_inside_autocast_on_a_gpu(fresh_options, monkeypatch):
    eng = _engine(fresh_options, monkeypatch)
    log_probs = eng.compute_log_probs(None, {})  # called outside autocast: the backward decides
    with _autocast(True):
        log_probs.sum().backward()
    assert torch.equal(eng.sampler.weight.grad, torch.full((2, 1), 2.0, device="cuda"))
    with torch.no_grad():  # old-policy values: no graph, no hook
        assert tuple(eng.compute_log_probs(None, {}).shape) == (2, 1)


def test_compute_log_probs_inside_train_batch_is_not_refused_on_a_gpu(fresh_options, monkeypatch):
    """The loss function of ``train_batch`` calls it: the backward is the engine's own, inside its autocast."""
    eng = _engine(fresh_options, monkeypatch)
    x, t, cond = flux2_tests.batch(eng._base_model())

    def loss_fn(outputs, _batch):
        return outputs.prediction.float().square().mean() + eng.compute_log_probs(None, {}).sum(), {}

    out = eng.train_batch({"noisy_latents": x, "timesteps": t, "conditioning": cond}, loss_fn)
    assert out["metrics"]["grad_norm"] > 0 and eng.sampler.weight.grad is not None
