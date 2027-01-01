###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FLOPs of a batch with packed text (``primus_diffusion_varlen``): every text position is counted at each sample's
real length, the mean over the batch, so the count equals what the samples cost run alone. A padded batch is
counted as before."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.data.packing import (  # noqa: E402
    CONDITIONING_KEY,
    TextPacking,
)
from primus.backends.diffusion.diffusers.metrics import flops as F  # noqa: E402
from primus.backends.diffusion.diffusers.metrics.throughput import (  # noqa: E402
    ThroughputCallback,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.metrics.test_flops_mfu import (  # noqa: E402
    _counted_flops,
    _Loop,
)


# (model, (latents, timestep, padded conditioning), real text lengths of the two samples)
def _wan():
    return tm.tiny_wan(), tm.wan_batch(2), (2, 4)  # the text is padded to 5


def _qwen():
    return tm.tiny_qwen_image(), tm.qwen_batch(2), (3, 6)


def _flux():
    from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux import tiny

    return tiny(), tm.flux_batch(2), (3, 6)


CASES = {"wan": _wan, "qwen": _qwen, "flux": _flux}


def _packed(cond, lengths):
    width = cond["encoder_hidden_states"].shape[1]
    out = dict(cond)
    out[CONDITIONING_KEY] = TextPacking(lengths, width).as_dict()
    return out


def _alone(latents, t, cond, i, length):
    """Sample ``i`` run alone: its real text rows only (and its mask, where the model takes one)."""
    one = {}
    for k, v in cond.items():
        if k == CONDITIONING_KEY:
            continue
        if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == cond["encoder_hidden_states"].shape[1]:
            one[k] = v[i : i + 1, :length]
        elif torch.is_tensor(v):
            one[k] = v[i : i + 1]
        elif isinstance(v, list):
            one[k] = v[i : i + 1]
        else:
            one[k] = v
    return latents[i : i + 1], t[i : i + 1], one


@pytest.mark.parametrize("which", list(CASES))
def test_a_packed_batch_is_counted_at_the_real_rows_of_each_sample(which):
    model, (latents, t, cond), lengths = CASES[which]()
    alone = []
    for i, n in enumerate(lengths):
        x, _, one = _alone(latents, t, cond, i, n)
        alone.append(model.flops_per_sample(x, one))
    packed = model.flops_per_sample(latents, _packed(cond, lengths))
    assert packed == pytest.approx(sum(alone) / len(alone), rel=1e-12)
    padded = model.flops_per_sample(latents, cond)
    assert min(alone) < packed < padded  # the padded rows are not counted


@pytest.mark.parametrize("which", list(CASES))
def test_the_packed_count_equals_a_real_forward_and_backward_of_each_sample_alone(which, monkeypatch):
    """Independent of the hook: the torch flop counter (linears) and the q/k shapes the attention really gets, for
    every sample run alone with its real text rows, equal the count of the packed batch."""
    model, (latents, t, cond), lengths = CASES[which]()
    counted = []
    for i, n in enumerate(lengths):
        x, ti, one = _alone(latents, t, cond, i, n)
        counted.append(_counted_flops(model, x, ti, one, monkeypatch, True))
    packed = model.flops_per_sample(latents, _packed(cond, lengths))
    assert packed == pytest.approx(sum(counted) / len(counted), rel=1e-12)


@pytest.mark.parametrize("which", list(CASES))
def test_a_packed_batch_without_padding_and_a_padded_batch_are_counted_as_before(which):
    model, (latents, t, cond), _ = CASES[which]()
    width = cond["encoder_hidden_states"].shape[1]
    assert model.flops_per_sample(latents, _packed(cond, (width, width))) == model.flops_per_sample(
        latents, cond
    )


def test_the_hook_reads_the_host_lengths_of_the_packing_and_they_match_its_cu_seqlens():
    packing = TextPacking((3, 1, 5), 6).as_dict()
    assert F.packed_text_lengths({CONDITIONING_KEY: packing}) == (3, 1, 5)
    assert torch.diff(packing["cu_seqlens"]).tolist() == [3, 1, 5]
    assert F.packed_text_lengths({"encoder_hidden_states": torch.zeros(1, 2, 3)}) is None
    assert F.packed_text_lengths(None) is None


def test_the_throughput_log_counts_the_packed_batch_once_per_composition():
    model, (latents, t, cond), lengths = _wan()
    cb = ThroughputCallback(peak_tflops=1.0)
    loop = _Loop(model)
    loop.last_batch = {"latents": latents, "conditioning": _packed(cond, lengths)}
    loop.step_batches = [loop.last_batch]
    out = cb.compute(loop, dt=1.0)
    per_sample = model.flops_per_sample(latents, _packed(cond, lengths))
    assert out["tflops_per_gpu"] == pytest.approx(per_sample * 2 / 1e12)
    assert len(cb._cache) == 1
    assert cb.compute(loop, dt=1.0)["tflops_per_gpu"] == out["tflops_per_gpu"] and len(cb._cache) == 1
    assert (
        cb.compute(_Loop(model), 1.0)["tflops_per_gpu"] > out["tflops_per_gpu"]
    )  # the padded batch counts more
