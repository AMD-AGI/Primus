###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Validation sampling inputs: the conditioning file is read as plain data, and the ``generate`` package must
register its callback (CPU)."""

import pickle
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.generate import validation  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402


def test_conditioning_file_is_plain_tensors_dicts_and_lists(tmp_path):
    cond = {"encoder_hidden_states": torch.zeros(2, 3, 4), "pooled_projections": torch.ones(2, 5)}
    neg = {"encoder_hidden_states": torch.ones(1, 3, 4), "text": "", "scale": 1.5}
    for name, payload in (
        ("list.pt", [cond]),
        ("dict.pt", {"conditioning": [cond], "negative_conditioning": neg}),
        ("single.pt", {"conditioning": cond}),
    ):
        torch.save(payload, tmp_path / name)
    conds, negative = validation.load_conditioning(str(tmp_path / "list.pt"))
    assert len(conds) == 1 and negative is None
    assert torch.equal(conds[0]["pooled_projections"], cond["pooled_projections"])
    conds, negative = validation.load_conditioning(str(tmp_path / "dict.pt"))
    assert len(conds) == 1 and negative["text"] == "" and negative["scale"] == 1.5
    conds, _ = validation.load_conditioning(str(tmp_path / "single.pt"))
    assert len(conds) == 1


class _Payload:
    """What a hostile ``torch.save`` file would carry: unpickling it calls ``__reduce__``."""

    def __reduce__(self):
        return (print, ("ran at load time",))


def test_conditioning_file_with_an_arbitrary_object_is_refused(tmp_path, capfd):
    path = tmp_path / "evil.pt"
    torch.save({"conditioning": [{"x": torch.zeros(1)}], "extra": _Payload()}, path)
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        validation.load_conditioning(str(path))
    assert "ran at load time" not in capfd.readouterr().out


@pytest.mark.parametrize("batch_size", [1, 2, 5])
def test_the_sample_count_comes_from_the_config_not_from_the_ranks_batch(batch_size):
    """With ``drop_last: false`` two ranks can hold batches of different sizes in one step. Every rank must run the same
    number of sharded forwards, so the count is ``num_samples`` whatever the batch size, and the prompts cycle.
    """
    callback = validation.ValidationSampler()
    callback.cfg = validation.ValidationConfig(every_n_steps=1, num_samples=3)
    callback._fixed = None
    prompts = torch.arange(batch_size, dtype=torch.float32).view(batch_size, 1, 1)
    batch = {"latents": torch.zeros(batch_size, 4, 2), "conditioning": {"encoder_hidden_states": prompts}}
    shape, conds, negative = callback._inputs(SimpleNamespace(last_batch=batch))
    assert shape == (4, 2) and negative is None
    assert [int(c["encoder_hidden_states"].item()) for c in conds] == [i % batch_size for i in range(3)]


def test_generate_package_must_register_the_validation_callback(monkeypatch):
    components.load_all()
    components._check_registrations(["generate"])  # registered: no error
    kept = [c for c in extension_points.step_callbacks if not isinstance(c, validation.ValidationSampler)]
    monkeypatch.setattr(extension_points, "step_callbacks", kept)
    with pytest.raises(ImportError, match="ValidationSampler"):
        components._check_registrations(["generate"])
