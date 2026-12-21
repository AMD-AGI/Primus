###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Validation sampling inside the trainer lifecycle (CPU, tiny Wan): schedule, files, determinism, LoRA policy,
fixed conditioning, decode on the writing rank, off by default, bad options refused at setup."""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.generate import core  # noqa: E402
from primus.backends.diffusion.diffusers.generate import validation as val  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.generate.test_generate import (  # noqa: E402
    FakeFluxPipe,
)
from tests.unit_tests.backends.diffusion.diffusers.trainer.test_trainer import (  # noqa: E402,F401
    _args,
    _trainer,
    tiny_source,
)

SAMPLER = {"kind": "ode", "shift": 3.0, "sigma_schedule": "scheduler"}


def _callback():
    (cb,) = [c for c in extension_points.step_callbacks if isinstance(c, val.ValidationSampler)]
    cb.calls.clear()
    return cb


def _run(tmp_path, steps=4, **extra):
    args = _args(
        tmp_path,
        training={"steps": steps, "output_dir": str(tmp_path / "out"), "save_steps": 0},
        primus_diffusion_sampler=SAMPLER,
        **extra,
    )
    t = _trainer(args)
    t.setup()
    t.init()
    cb = _callback()
    t.train()
    return t, cb


def _files(tmp_path, step):
    d = tmp_path / "out" / "validation" / f"step_{step:07d}"
    return sorted(os.listdir(d)) if d.is_dir() else None


def test_samples_every_n_steps_into_the_output_dir(tmp_path, fresh_options, tiny_source):
    t, cb = _run(tmp_path, primus_diffusion_validation={"every_n_steps": 2, "num_samples": 2, "num_steps": 2})
    assert cb.calls == [2, 4]
    assert _files(tmp_path, 2) == ["sample_00_latents.pt", "sample_01_latents.pt"]
    assert _files(tmp_path, 1) is None and _files(tmp_path, 3) is None
    lat = torch.load(tmp_path / "out" / "validation" / "step_0000002" / "sample_00_latents.pt")
    assert lat.shape == (1, 4, 2, 4, 4) and lat.isfinite().all()  # the training batch's latent shape, batch 1


def test_noise_is_fixed_so_two_validations_differ_only_by_the_policy(tmp_path, fresh_options, tiny_source):
    t, cb = _run(
        tmp_path,
        primus_diffusion_validation={"every_n_steps": 2, "num_samples": 1, "num_steps": 2, "seed": 3},
    )
    a = torch.load(tmp_path / "out" / "validation" / "step_0000002" / "sample_00_latents.pt")
    b = torch.load(tmp_path / "out" / "validation" / "step_0000004" / "sample_00_latents.pt")
    assert not torch.equal(a, b)  # the weights moved between the two
    again = cb.validate(t.loop, 4)[0]  # the policy has not moved since step 4: same noise, same output
    assert torch.equal(again, b)


def test_off_by_default_registers_a_callback_that_does_nothing(tmp_path, fresh_options, tiny_source):
    t, cb = _run(tmp_path)
    assert cb.calls == [] and not (tmp_path / "out" / "validation").exists()


def test_lora_policy_is_sampled_with_the_adapter_on(tmp_path, fresh_options, tiny_source):
    t, cb = _run(
        tmp_path,
        primus_diffusion_lora={"rank": 2},
        primus_diffusion_validation={"every_n_steps": 4, "num_steps": 2},
    )
    on = cb.validate(t.loop, 4)[0]
    with t.engine.disable_adapter():
        off = cb.validate(t.loop, 4)[0]
    assert not torch.allclose(on, off, atol=1e-6)  # the trained adapter changes the sample


def test_fixed_conditioning_file_is_used_and_cycled(tmp_path, fresh_options, tiny_source):
    _, _, cond = tm.wan_batch(batch_size=1, seed=11)
    path = tmp_path / "prompts.pt"
    torch.save({"conditioning": [cond]}, path)
    t, cb = _run(
        tmp_path,
        primus_diffusion_validation={
            "every_n_steps": 4, "num_samples": 2, "num_steps": 2, "conditioning_path": str(path),
        },
    )  # fmt: skip
    a = torch.load(tmp_path / "out" / "validation" / "step_0000004" / "sample_00_latents.pt")
    b = torch.load(tmp_path / "out" / "validation" / "step_0000004" / "sample_01_latents.pt")
    assert a.shape == b.shape and not torch.equal(a, b)  # same prompt, different noise (seed + i)


def test_bad_options_fail_in_setup(tmp_path, fresh_options, tiny_source):
    for bad, msg in (
        ({"every_n_steps": 2, "decode": "flux"}, "pipeline_path"),
        ({"every_n_steps": 2, "decode": "sdxl", "pipeline_path": "p"}, "flux or wan"),
        ({"every_n_steps": -1}, "every_n_steps"),
        ({"every_n_steps": 2, "conditioning_path": str(tmp_path / "missing.pt")}, "not a file"),
        ({"every_n_steps": 2, "cfg_scale": 4.0}, "negative_conditioning"),
        ({"every_n_steps": 2, "typo": 1}, "typo"),
    ):
        t = _trainer(_args(tmp_path, primus_diffusion_validation=bad))
        with (
            pytest.raises(ValueError, match=msg)
            if "not a file" not in msg
            else pytest.raises(FileNotFoundError, match=msg)
        ):
            t.setup()


def test_the_decode_path_writes_images_on_the_writing_rank_only(tmp_path, monkeypatch, fresh_options):
    options.load(
        {"primus_diffusion_validation": {"every_n_steps": 1, "decode": "flux", "pipeline_path": "p"}}
    )
    cb = val.ValidationSampler()
    cb.cfg = val.ValidationConfig.from_options()
    loaded = []
    monkeypatch.setattr(core, "load_stock_pipeline", lambda *a, **k: loaded.append(a) or FakeFluxPipe())
    flux = PrimusFluxTransformer(**tm.FLUX_CONFIG).eval()
    trainer = SimpleNamespace(output_dir=str(tmp_path), engine=SimpleNamespace(_base_model=lambda: flux))
    latents, _, cond = tm.flux_batch(batch_size=1)
    cb._write(trainer, 5, [latents], [cond])
    out = tmp_path / "validation" / "step_0000005"
    assert sorted(os.listdir(out)) == ["sample_00.png", "sample_00_latents.pt"]
    cb._write(trainer, 6, [latents], [cond])
    assert len(loaded) == 1  # the VAE pipeline is loaded once
    monkeypatch.setattr(val, "_rank", lambda: 1)
    assert cb._writer_rank(None) is False
