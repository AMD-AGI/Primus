###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``engine._to_device`` copies a CPU batch to a CUDA device pinned, ``non_blocking`` and with
``record_stream`` (the path taken when ``prefetch_to_device`` is off), with the values the blocking copy gives.

No GPU here: the CUDA branch runs with the target kept on the CPU (``_is_cuda`` forced True) and the pinning, the copy flag
and ``record_stream`` recorded.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.engine import engine as eng  # noqa: E402
from primus.backends.diffusion.diffusers.objectives import h2d  # noqa: E402


def batch():
    g = torch.Generator().manual_seed(0)
    return {
        "latents": torch.randn(2, 4, 3, 3, generator=g),
        "mask": torch.ones(2, 5, dtype=torch.bool),
        "ids": torch.arange(3),
        "conditioning": {"encoder_hidden_states": torch.randn(2, 5, 8, generator=g)},
        "list": [torch.randn(2, generator=g), torch.randn(2, generator=g)],
        "meta": "text",
    }


def flat(b):
    out = []
    for k in sorted(b):
        v = b[k]
        if torch.is_tensor(v):
            out.append(v)
        elif isinstance(v, dict):
            out += flat(v)
        elif isinstance(v, (list, tuple)):
            out += list(v)
    return out


@pytest.fixture
def cuda_like(monkeypatch):
    log = {"pinned": 0, "nb": [], "recorded": 0}
    orig_to = torch.Tensor.to

    def pin(self, *a, **k):
        log["pinned"] += 1
        return self

    def to(self, *a, **k):
        if a and isinstance(a[0], (torch.device, str)):
            log["nb"].append(bool(k.get("non_blocking")))
        return orig_to(self, *a, **k)

    def record_stream(self, stream):
        assert stream == "current-stream"
        log["recorded"] += 1

    monkeypatch.setattr(h2d, "_is_cuda", lambda device: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream, raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: "current-stream")
    return log


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_every_cpu_tensor_goes_pinned_non_blocking_with_record_stream_and_bitwise(
    cuda_like, monkeypatch, dtype
):
    got = eng._to_device(batch(), "cpu", dtype)
    n = len(flat(batch()))
    assert cuda_like["pinned"] == n and cuda_like["nb"] == [True] * n and cuda_like["recorded"] == n
    monkeypatch.setattr(h2d, "_is_cuda", lambda device: False)  # the blocking path
    ref = eng._to_device(batch(), "cpu", dtype)
    for a, b in zip(flat(got), flat(ref)):
        assert a.dtype == b.dtype and torch.equal(a, b)
    assert got["meta"] == "text"
    # floats follow the model dtype, integers and masks are kept
    assert got["ids"].dtype == torch.int64 and got["mask"].dtype == torch.bool
    assert got["latents"].dtype == (dtype or torch.float32)


def test_a_cpu_target_is_the_plain_blocking_path(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: seen.append(1), raising=False)
    got = eng._to_device(batch(), "cpu", torch.bfloat16)
    assert seen == [] and got["latents"].dtype == torch.bfloat16


def test_timesteps_guidance_and_sigmas_keep_their_precision_under_a_bf16_engine():
    """bf16 rounds 0.123456 to 0.12353515625: a continuous position is not cast with the activations. Latents and the
    other floating tensors still follow the model dtype; the keys also protect a tensor inside a nested mapping.
    """
    t = torch.tensor([0.123456, 0.7654321])
    b = {
        "latents": torch.randn(2, 4, 3, 3),
        "timesteps": t.clone(),
        "guidance": torch.tensor([3.5, 4.123456]),
        "sigmas": [torch.tensor([0.123456]), torch.tensor([0.5])],
        "conditioning": {"guidance": torch.tensor([0.123456]), "encoder_hidden_states": torch.randn(2, 5, 8)},
    }
    got = eng._to_device(b, "cpu", torch.bfloat16)
    assert got["latents"].dtype == torch.bfloat16
    assert got["timesteps"].dtype == torch.float32 and torch.equal(got["timesteps"], t)
    assert got["guidance"].dtype == torch.float32 and torch.equal(got["guidance"], b["guidance"])
    assert all(x.dtype == torch.float32 for x in got["sigmas"]) and torch.equal(
        got["sigmas"][0], b["sigmas"][0]
    )
    assert got["conditioning"]["guidance"].dtype == torch.float32
    assert got["conditioning"]["encoder_hidden_states"].dtype == torch.bfloat16
