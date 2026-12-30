###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Generation CLI and core on tiny random models (CPU): fake text encoder and VAE, the real Primus model, sampler,
export loading, LoRA adapter loading, options and the CLI entry point."""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")
yaml = pytest.importorskip("yaml")

from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from diffusers.image_processor import VaeImageProcessor  # noqa: E402
from diffusers.video_processor import VideoProcessor  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
)
from primus.backends.diffusion.diffusers.export.exporter import (  # noqa: E402
    export_tensors,
)
from primus.backends.diffusion.diffusers.generate import cli, core  # noqa: E402
from primus.backends.diffusion.diffusers.generate.config import (  # noqa: E402
    SECTION,
    GenerateConfig,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
from primus.core.utils import logger as primus_logger  # noqa: E402
from primus.core.utils.module_utils import log_rank_0  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

WAN16 = dict(tm.WAN_CONFIG, in_channels=16, out_channels=16)  # the Wan 2.1 VAE has 16 channels


class _Vae(torch.nn.Module):
    """Decodes by taking the first three latent channels (a stand-in with the pipeline's ``decode`` signature)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def decode(self, x, return_dict=False):
        return (torch.tanh(x[:, :3].float()),)


class _WeightsElsewhereVae(torch.nn.Module):
    """A VAE whose weights are not where the latents are (the GPU pipeline of validation sampling, which keeps its
    samples on the host). ``decode`` refuses an input on another device or dtype, as a real VAE does. The weights are on
    the meta device, so the test needs no GPU."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.empty(1, device="meta", dtype=torch.bfloat16), requires_grad=False)

    def decode(self, x, return_dict=False):
        if x.device != self.w.device or x.dtype != self.w.dtype:
            raise RuntimeError(
                f"decode got {x.device} {x.dtype}, the weights are on {self.w.device} {self.w.dtype}"
            )
        return (x[:, :3],)


def _keep_the_decoded_tensor():
    return SimpleNamespace(
        postprocess=lambda image, output_type: [image], postprocess_video=lambda video, output_type: [[video]]
    )


def _embeds(prompt, shape):
    g = torch.Generator().manual_seed(sum(map(ord, prompt)) + 1)
    return torch.randn(shape, generator=g)


class FakeFluxPipe:
    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    vae = _Vae()
    image_processor = VaeImageProcessor(vae_scale_factor=16)

    def encode_prompt(self, prompt, prompt_2, device, num_images_per_prompt, max_sequence_length):
        return _embeds(prompt, (1, 6, 32)), _embeds(prompt + "p", (1, 16)), torch.zeros(6, 3)


class FakeWanPipe:
    scheduler = type("S", (), {"config": {"_class_name": "UniPCMultistepScheduler", "flow_shift": 3.0}})()
    vae = _Vae()
    video_processor = VideoProcessor(vae_scale_factor=8)
    vae_scale_factor_temporal, vae_scale_factor_spatial = 4, 8

    def encode_prompt(
        self,
        prompt,
        negative_prompt,
        do_classifier_free_guidance,
        num_videos_per_prompt,
        max_sequence_length,
        device,
    ):
        neg = _embeds("neg" + (negative_prompt or ""), (1, 5, 24)) if do_classifier_free_guidance else None
        return _embeds(prompt, (1, 5, 24)), neg


def _cfg(tmp_path, model="flux", **kw):
    base = dict(
        model=model, model_path="unused", pipeline_path="unused", prompts=("a fox",), output_dir=str(tmp_path / "out"),
        height=32, width=32, frames=5, num_steps=3, dtype="float32", device="cpu", seed=4,
    )  # fmt: skip
    return GenerateConfig(**{**base, **kw})


def _flux(seed=0, **kw):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**{**tm.FLUX_CONFIG, **kw}).eval()


def _wan(seed=0):
    torch.manual_seed(seed)
    return PrimusWanTransformer(**WAN16).eval()


# ---------------------------------------------------------------------------------------- config
def test_config_requires_and_validates(fresh_options, tmp_path):
    for bad in (
        dict(model="sdxl"), dict(prompts=()), dict(dtype="int8"), dict(height=30), dict(output_dir=""),
    ):  # fmt: skip
        with pytest.raises(ValueError):
            _cfg(tmp_path, **bad)


def test_config_reads_the_yaml_section_and_rejects_a_typo(fresh_options):
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    options.load({SECTION: {"model": "wan", "model_path": "m", "pipeline_path": "p", "output_dir": "o",
                            "prompt": ["a", "b"], "cfg_scale": 5, "frames": 9}})  # fmt: skip
    options.validate()
    c = GenerateConfig.from_options()
    assert (c.model, c.prompts, c.cfg_scale, c.frames, c.seed) == ("wan", ("a", "b"), 5.0, 9, 0)
    options.load({SECTION: {"model": "wan", "promt": "x"}})
    with pytest.raises(ValueError, match="promt"):
        options.validate()


# ---------------------------------------------------------------------------------------- flux
def test_flux_generation_is_deterministic_and_seeded(tmp_path):
    cfg, model, pipe = _cfg(tmp_path), _flux(), FakeFluxPipe()
    a = core.generate(model, pipe, cfg)[0]
    b = core.generate(model, pipe, cfg)[0]
    c = core.generate(model, pipe, _cfg(tmp_path, seed=5))[0]
    assert torch.equal(a.latents, b.latents) and not torch.allclose(a.latents, c.latents)
    assert a.latents.shape == (1, 4, 16) and a.latents.isfinite().all()
    assert len(a.images) == 1 and a.images[0].size == (4, 4)  # the fake VAE keeps the 4x4 latent grid


def test_decode_moves_host_latents_to_the_vae_device_and_dtype():
    """The latents of a validation sample are on the host; the pipeline's VAE is on the GPU."""
    processor = _keep_the_decoded_tensor()
    flux_pipe = SimpleNamespace(vae=_WeightsElsewhereVae(), image_processor=processor)
    latents, _, cond = tm.flux_batch(batch_size=1)
    (image,) = core.decode_flux(_flux(), flux_pipe, latents, cond)
    assert image.device.type == "meta" and image.dtype == torch.bfloat16
    wan_pipe = SimpleNamespace(vae=_WeightsElsewhereVae(), video_processor=processor)
    (video,) = core.decode_wan(_wan(), wan_pipe, torch.randn(1, 16, 2, 4, 4))
    assert video.device.type == "meta" and video.dtype == torch.bfloat16


def test_flux_one_step_is_the_euler_step_by_hand(tmp_path):
    cfg, model, pipe = _cfg(tmp_path, num_steps=1), _flux(), FakeFluxPipe()
    got = core.generate(model, pipe, cfg)[0].latents
    adapter = core.FluxAdapter(model, pipe, cfg)
    prep = adapter.prepare("a fox", torch.device("cpu"))
    noise = adapter.noise(torch.Generator().manual_seed(cfg.seed), torch.float32)
    sigma0 = prep.sampler.sigmas(1)[0]
    with torch.no_grad():
        v = model.predict(noise, sigma0.expand(1), prep.conditioning)
    torch.testing.assert_close(got, noise + (0.0 - sigma0) * v, rtol=1e-5, atol=1e-6)


def test_flux_prompts_get_their_own_outputs_and_files(tmp_path):
    cfg = _cfg(tmp_path, prompts=("a fox", "a cat"), save_latents=True)
    res = core.generate(_flux(), FakeFluxPipe(), cfg)
    assert not torch.allclose(res[0].latents, res[1].latents)
    paths = core.write_outputs(res, cfg)
    assert sorted(os.path.basename(p) for p in paths) == [
        "sample_0000.png", "sample_0000_latents.pt", "sample_0001.png", "sample_0001_latents.pt",
    ]  # fmt: skip


def test_flux_cfg_uses_the_negative_branch_and_embedded_guidance_reaches_the_model(tmp_path):
    base = core.generate(_flux(), FakeFluxPipe(), _cfg(tmp_path))[0].latents
    cfg = core.generate(_flux(), FakeFluxPipe(), _cfg(tmp_path, cfg_scale=4.0, negative_prompt="blurry"))[
        0
    ].latents
    assert not torch.allclose(base, cfg)
    dev, seen = _flux(guidance_embeds=True), []
    orig = dev.predict
    dev.predict = lambda x, t, c, guidance=None: (seen.append(guidance), orig(x, t, c, guidance=guidance))[1]
    core.generate(dev, FakeFluxPipe(), _cfg(tmp_path, guidance_scale=3.5))
    assert seen and all(torch.equal(g, torch.full((1,), 3.5)) for g in seen)


def test_sampler_section_wins_over_the_family_default(tmp_path, fresh_options):
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    options.load({"primus_diffusion_sampler": {"sigma_schedule": "scheduler"}})
    explicit = core.FluxAdapter(_flux(), FakeFluxPipe(), _cfg(tmp_path)).prepare("x", torch.device("cpu"))
    assert explicit.sampler.config.sigma_schedule == "scheduler"
    options.load({})
    default = core.FluxAdapter(_flux(), FakeFluxPipe(), _cfg(tmp_path)).prepare("x", torch.device("cpu"))
    assert default.sampler.config.sigma_schedule == "linspace"


# ---------------------------------------------------------------------------------------- export + LoRA through the CLI
def _save_export(tmp_path):
    model = _flux()
    model.save_pretrained(str(tmp_path / "export"))
    return str(tmp_path / "export")


def _save_adapter(tmp_path):
    torch.manual_seed(0)
    eng = DiffusersEngine(_flux(), EngineConfig(lr=1e-2, lora=LoraConfig(rank=4)))
    eng.initialize()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for n, p in eng.module.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    d = tmp_path / "lora"
    d.mkdir()
    save_file(
        {k: v.contiguous() for k, v in export_tensors(eng.module, lora_only=True)},
        str(d / "pytorch_lora_weights.safetensors"),
    )
    return str(d), eng


def test_load_model_reads_the_export_and_the_lora_adapter_changes_the_output(tmp_path):
    export = _save_export(tmp_path)
    plain = core.load_model(_cfg(tmp_path, model_path=export))
    ref = _flux()
    for a, b in zip(plain.parameters(), ref.parameters()):
        assert torch.equal(a, b)
    adapter_dir, eng = _save_adapter(tmp_path)
    with_lora = core.load_model(_cfg(tmp_path, model_path=export, lora_path=adapter_dir))
    pipe = FakeFluxPipe()
    base = core.generate(plain, pipe, _cfg(tmp_path))[0].latents
    tuned = core.generate(with_lora, pipe, _cfg(tmp_path))[0].latents
    assert not torch.allclose(base, tuned, atol=1e-4)
    # the loaded adapter reproduces the trained policy's generation
    want = core.generate(eng.module, pipe, _cfg(tmp_path))[0].latents
    torch.testing.assert_close(tuned, want, rtol=1e-4, atol=1e-5)


def test_cli_end_to_end_with_overrides(tmp_path, monkeypatch, fresh_options, capsys):
    export = _save_export(tmp_path)
    conf = tmp_path / "gen.yaml"
    conf.write_text(
        yaml.safe_dump(
            {SECTION: dict(model="flux", model_path=export, pipeline_path="p", output_dir=str(tmp_path / "o"),
                           prompt="a fox", height=32, width=32, num_steps=2, dtype="float32", device="cpu")}
        )
    )  # fmt: skip
    monkeypatch.setattr(core, "load_pipeline", lambda cfg: FakeFluxPipe())
    assert cli.main(["--config", str(conf), "--set", "seed=9", "--set", "save_latents=true"]) == 0
    printed = capsys.readouterr().out.split()
    assert [os.path.basename(p) for p in printed] == ["sample_0000.png", "sample_0000_latents.pt"]
    assert all(os.path.isfile(p) for p in printed)
    first = torch.load(printed[1])
    cli.main(["--config", str(conf), "--set", "seed=9", "--set", "save_latents=true"])
    assert torch.equal(first, torch.load(printed[1]))  # same seed, same latents


def test_cli_prints_only_the_paths_when_a_loader_logs(tmp_path, monkeypatch, fresh_options, capsys):
    """Before the Primus logger is set up it writes to standard output; the CLI must keep that off the path list."""
    export = _save_export(tmp_path)
    conf = tmp_path / "gen.yaml"
    conf.write_text(
        yaml.safe_dump(
            {SECTION: dict(model="flux", model_path=export, pipeline_path="p", output_dir=str(tmp_path / "o"),
                           prompt="a fox", height=32, width=32, num_steps=2, dtype="float32", device="cpu")}
        )
    )  # fmt: skip
    real_load_model = core.load_model

    def loud_load_model(cfg):
        log_rank_0("loading the model")
        return real_load_model(cfg)

    monkeypatch.setattr(primus_logger, "_logger", None)
    monkeypatch.setattr(core, "load_model", loud_load_model)
    monkeypatch.setattr(core, "load_pipeline", lambda cfg: FakeFluxPipe())
    assert cli.main(["--config", str(conf)]) == 0
    out, err = capsys.readouterr()
    assert [os.path.basename(p) for p in out.split()] == ["sample_0000.png"]
    assert "loading the model" in err


# ---------------------------------------------------------------------------------------- wan
def test_wan_video_generation_frames_and_cfg(tmp_path):
    cfg = _cfg(tmp_path, model="wan", cfg_scale=5.0, negative_prompt="blurry")
    res = core.generate(_wan(), FakeWanPipe(), cfg)[0]
    assert res.latents.shape == (1, 16, 2, 4, 4)  # (5 - 1) // 4 + 1 latent frames
    assert len(res.images) == 2 and res.images[0].size == (4, 4)
    paths = core.write_outputs([res], cfg)
    assert [os.path.basename(p) for p in paths if p.endswith(".png")] == ["frame_0000.png", "frame_0001.png"]
    plain = core.generate(_wan(), FakeWanPipe(), _cfg(tmp_path, model="wan"))[0]
    assert not torch.allclose(plain.latents, res.latents)
    again = core.generate(_wan(), FakeWanPipe(), _cfg(tmp_path, model="wan"))[0]
    assert torch.equal(plain.latents, again.latents)


def test_wan_uses_the_pipelines_flow_shift_and_refuses_a_timestep_expert(tmp_path):
    m = _wan()
    prep = core.WanAdapter(m, FakeWanPipe(), _cfg(tmp_path, model="wan")).prepare("x", torch.device("cpu"))
    assert prep.sampler.config.shift == 3.0 and prep.sampler.config.sigma_schedule == "scheduler"
    m.sigma_window = lambda: (0.0, 0.9)
    with pytest.raises(ValueError, match="timestep expert"):
        core.WanAdapter(m, FakeWanPipe(), _cfg(tmp_path, model="wan"))
    with pytest.raises(ValueError, match="1 \\+ a multiple of 4"):
        core.generate(_wan(), FakeWanPipe(), _cfg(tmp_path, model="wan", frames=6))
