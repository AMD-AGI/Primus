###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# requires-diffusers
"""In-tree real-encoder routes of the online sources (Wan 2.1 and FLUX.1) on tiny random models written to disk in the
pipeline layout (subfolders ``vae``, ``text_encoder``, ``tokenizer``, ...): config, component loading, the encoder
outputs, the load / first-call log lines, the ``online`` source end to end (CPU, no download)."""

import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from primus.backends.diffusion.diffusers.data import encoders, online  # noqa: E402
from primus.backends.diffusion.diffusers.data.config import (  # noqa: E402
    SECTION,
    DataConfig,
)
from primus.backends.diffusion.diffusers.data.encoders import (  # noqa: E402
    FluxText,
    FluxVae,
    OnlineEncoderConfig,
    WanText,
    WanVae,
    build_parts,
    prompt_clean,
)

VOCAB = {"<pad>": 0, "</s>": 1, "<unk>": 2, **{f"w{i}": 3 + i for i in range(20)}}
PROMPTS = ["w1 w2 w3", "w4 &amp;  w5", "w6"]


def _tokenizer(path, max_len):
    from transformers import PreTrainedTokenizerFast

    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(VOCAB, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=t, pad_token="<pad>", eos_token="</s>", unk_token="<unk>", model_max_length=max_len
    ).save_pretrained(path)


@pytest.fixture(scope="module")
def pipelines(tmp_path_factory):
    """``{"flux": dir, "wan": dir}``: tiny pipelines in the released layout."""
    from diffusers import AutoencoderKL, AutoencoderKLWan
    from transformers import (
        CLIPTextConfig,
        CLIPTextModel,
        T5Config,
        T5EncoderModel,
        UMT5Config,
        UMT5EncoderModel,
    )

    t5 = {"vocab_size": 32, "d_model": 16, "d_kv": 4, "d_ff": 32, "num_layers": 1, "num_heads": 2}
    flux = tmp_path_factory.mktemp("flux_pipe")
    _tokenizer(str(flux / "tokenizer"), 7)  # CLIP-like (the real one is 77)
    _tokenizer(str(flux / "tokenizer_2"), 12)  # T5-like (the real one is 512)
    T5EncoderModel(T5Config(**t5)).save_pretrained(flux / "text_encoder_2")
    CLIPTextModel(
        CLIPTextConfig(
            vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, max_position_embeddings=16, projection_dim=8,
            bos_token_id=0, eos_token_id=1,
        )
    ).save_pretrained(flux / "text_encoder")  # fmt: skip
    AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2, block_out_channels=(8, 8), layers_per_block=1,
        latent_channels=4, norm_num_groups=4,
    ).save_pretrained(flux / "vae")  # fmt: skip
    wan = tmp_path_factory.mktemp("wan_pipe")
    _tokenizer(str(wan / "tokenizer"), 9)
    UMT5EncoderModel(UMT5Config(**t5)).save_pretrained(wan / "text_encoder")
    AutoencoderKLWan(
        base_dim=8, z_dim=16, dim_mult=[1, 2], num_res_blocks=1, temperal_downsample=[False]
    ).save_pretrained(wan / "vae")
    return {"flux": str(flux), "wan": str(wan)}


@pytest.fixture
def clips(tmp_path):
    """Four captioned PNG images (the reader takes frame 0 of an image)."""
    import numpy as np
    from PIL import Image

    with open(tmp_path / "captions.jsonl", "w") as f:
        for i in range(4):
            Image.fromarray(np.full((20, 30, 3), 40 * i, dtype=np.uint8)).save(tmp_path / f"c{i}.png")
            f.write(json.dumps({"file": f"/orig/c{i}.png", "caption": f"w{i + 1} w{i + 2}"}) + "\n")
    return str(tmp_path)


@pytest.fixture
def log(monkeypatch):
    lines = []
    monkeypatch.setattr(online, "announce", lines.append)
    monkeypatch.setattr(encoders, "announce", lines.append)
    return lines


@pytest.fixture
def opts(clean_options):
    from primus.backends.diffusion.diffusers.data import config  # noqa: F401

    clean_options.declare(SECTION, *DataConfig.__dataclass_fields__, "online")

    def load(**data):
        clean_options.load({SECTION: data})
        return clean_options

    return load


def route(kind, pipe, clips, **kw):
    base = {"route": kind, "model": pipe, "clips_dir": clips, "captions": clips + "/captions.jsonl"}
    return {**base, **kw}


# ---------------------------------------------------------------------------------------------- config
def test_online_config_validation():
    assert OnlineEncoderConfig.from_mapping(None) is None
    c = OnlineEncoderConfig.from_mapping({"route": "wan", "model": "m", "text_max_length": 100})
    assert (c.route, c.text_max_length, c.t5_max_length) == ("wan", 100, None)
    assert c.sample is False  # the default is the posterior mean, as AutoModel
    assert OnlineEncoderConfig.from_mapping({"route": "wan", "sample": True}).sample is True
    for bad, msg in (
        ({"model": "m"}, "route"),
        ({"route": "hunyuan"}, "route"),
        ({"route": "wan", "modle": "m"}, "unknown"),
        ({"route": "wan", "text_dtype": "int8"}, "text_dtype"),
        ({"route": "flux", "t5_max_length": -1}, ">= 1"),
        ({"route": "flux", "size": True}, ">= 1"),
        ({"route": "wan", "sample": "yes"}, "true or false"),
        ({"route": "flux", "sample": True}, "route: wan"),
        ({"route": "flux", "sample": False}, "sample are for route: wan"),
    ):
        with pytest.raises(ValueError, match=msg):
            OnlineEncoderConfig.from_mapping(bad)
    with pytest.raises(ValueError, match="model"):
        OnlineEncoderConfig(route="wan").component("vae", "vae")
    assert OnlineEncoderConfig(route="wan", vae_path="/x/vae").component("vae", "vae") == ("/x/vae", {})


def test_prompt_clean_matches_the_wan_pipeline():
    assert prompt_clean("  a &amp;&amp;  b \n c ") == "a && b c"


# ---------------------------------------------------------------------------------------------- Wan
def test_wan_text_trims_and_pads_with_zero_and_logs(pipelines, log):
    cfg = OnlineEncoderConfig(route="wan", model=pipelines["wan"], text_max_length=9)
    enc = WanText(cfg, "cpu")
    assert any("online encoder loaded: text_encoder UMT5EncoderModel" in m and "float32" in m for m in log)
    embeds, mask = enc.encode(PROMPTS)
    assert embeds.shape == (3, 9, 16) and mask.shape == (3, 9) and mask.dtype == torch.bool
    assert mask.sum(1).tolist() == [
        3,
        3,
        1,
    ]  # words of the cleaned prompt ("&amp;" -> "&"; no eos in this tokenizer)
    assert embeds[~mask].abs().sum() == 0 and embeds[mask].abs().sum() > 0  # rows past the prompt are zero
    enc.encode(PROMPTS)
    assert sum("online encoder first call: WanText" in m for m in log) == 1  # once, not per call


def test_wan_text_respects_dtype_on_a_non_cuda_device(pipelines):
    cfg = OnlineEncoderConfig(route="wan", model=pipelines["wan"], text_dtype="bfloat16")
    assert WanText(cfg, "cpu").enc.dtype == torch.float32  # half precision only on the GPU, as AutoModel
    assert WanVae(cfg, "cpu").vae.dtype == torch.float32


def test_wan_vae_sample_is_seeded_and_frozen(pipelines, log):
    vae = WanVae(OnlineEncoderConfig(route="wan", model=pipelines["wan"], sample=True), "cpu")
    assert any("online encoder loaded: vae AutoencoderKLWan" in m and "/vae" in m for m in log)
    assert not any(p.requires_grad for p in vae.vae.parameters()) and not vae.vae.training
    px = torch.randn(2, 3, 5, 16, 16)
    a = vae.encode(px, generator=torch.Generator().manual_seed(1))
    b = vae.encode(px, generator=torch.Generator().manual_seed(1))
    c = vae.encode(px, generator=torch.Generator().manual_seed(2))
    assert a.shape == (2, 16, 5, 8, 8) and a.dtype == torch.float32
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert online._accepts_generator(vae.encode)
    assert "posterior=sample" in vae.describe()


def test_wan_vae_encodes_the_posterior_mean_by_default_and_a_sample_on_request(pipelines):
    px = torch.randn(2, 3, 5, 16, 16)
    mean_vae = WanVae(OnlineEncoderConfig(route="wan", model=pipelines["wan"]), "cpu")
    sample_vae = WanVae(OnlineEncoderConfig(route="wan", model=pipelines["wan"], sample=True), "cpu")
    with torch.no_grad():
        dist = mean_vae.vae.encode(px).latent_dist
    assert dist.std.abs().max() > 0  # a random-weight posterior is not degenerate: mean and sample differ
    # default (sample: false): the posterior mean, whatever generator the source hands over
    a = mean_vae.encode(px, generator=torch.Generator().manual_seed(1))
    b = mean_vae.encode(px, generator=torch.Generator().manual_seed(2))
    assert torch.equal(a, dist.mean.float()) and torch.equal(a, b)
    assert "posterior=mean" in mean_vae.describe()
    # sample: true: a draw around that mean, seeded
    s1 = sample_vae.encode(px, generator=torch.Generator().manual_seed(1))
    s2 = sample_vae.encode(px, generator=torch.Generator().manual_seed(1))
    assert torch.equal(s1, s2) and not torch.equal(s1, a) and s1.shape == a.shape
    assert torch.equal(s1, dist.sample(generator=torch.Generator().manual_seed(1)).float())


def test_wan_vae_sample_keeps_a_posterior_std_below_float16_resolution():
    """The Wan posterior std (about 1e-4) is below the float16 spacing of latents of magnitude 2 to 4 (about 2e-3): a
    draw computed in the VAE dtype rounds the noise away and returns the mean. The sample is drawn in float32.
    """
    import types

    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

    g = torch.Generator().manual_seed(0)
    mean = torch.empty(1, 16, 3, 8, 8).uniform_(2.0, 3.9, generator=g)
    logvar = torch.full_like(mean, 2 * torch.log(torch.tensor(1e-4)).item())
    params = torch.cat([mean, logvar], dim=1).half()
    stub = types.SimpleNamespace(
        dtype=torch.float16,
        device=torch.device("cpu"),
        encode=lambda x: types.SimpleNamespace(latent_dist=DiagonalGaussianDistribution(params)),
    )
    vae = WanVae.__new__(WanVae)
    vae.sample, vae.vae = True, stub
    dist = stub.encode(None).latent_dist
    mean16, std = dist.mean.float(), torch.exp(0.5 * dist.logvar.float())
    assert 5e-5 < std.min() and std.max() < 2e-4  # the posterior of the stub

    # the premise: a draw in the VAE dtype is the mean, bit for bit
    assert torch.equal(dist.sample(generator=torch.Generator().manual_seed(1)).float(), mean16)

    px = torch.zeros(1, 3, 9, 16, 16)
    out = vae.encode(px, generator=torch.Generator().manual_seed(1))
    again = vae.encode(px, generator=torch.Generator().manual_seed(1))
    other = vae.encode(px, generator=torch.Generator().manual_seed(2))
    assert out.dtype == torch.float32 and torch.equal(out, again)
    z = (out - mean16) / std  # a posterior draw: z ~ N(0, 1), mean |z| = 0.80
    assert 0.7 < z.abs().mean() < 0.9 and z.abs().max() < 6.5
    assert 0.9 < (out - other).abs().mean() / std.mean() < 1.4  # two independent draws: 1.13 std on average


def test_wan_route_through_the_online_source(pipelines, clips, opts, log):
    from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource

    opts(
        normalize_latents=True, batch_size=2, prefetch=0, shuffle=False, bucketing="none", sync_shapes=False,
        online=route("wan", pipelines["wan"], clips, frames=5, height=16, width=16, text_max_length=9),
    )  # fmt: skip
    dc = DataConfig.from_options()
    src = OnlineEncodingSource(*build_parts(dc, {}, "cpu", route="wan"), dc, device="cpu")
    it = iter(src)
    b1, b2 = next(it), next(it)
    assert b1["latents"].shape == (2, 16, 5, 8, 8)
    assert (
        b1["conditioning"]["text_embeds"].shape == (2, 9, 16)
        and b1["conditioning"]["text_mask"].dtype == torch.bool
    )
    assert b1["video_paths"] == ["c0.png", "c1.png"] and b2["video_paths"] == ["c2.png", "c3.png"]
    first = [m for m in log if "online source first encode call" in m]
    assert len(first) == 1 and "AutoencoderKLWan" in first[0] and "UMT5EncoderModel" in first[0]
    assert "device=cpu" in first[0] and "dtype=torch.float32" in first[0]
    assert "posterior=mean" in first[0]  # the default
    assert sum("online encoder loaded" in m for m in log) == 2  # vae, text_encoder


def test_wan_route_sample_key_reaches_the_vae_through_the_options(pipelines, clips, opts, log):
    from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource

    def first_latents(**extra):
        opts(
            normalize_latents=True, batch_size=2, prefetch=0, shuffle=False, bucketing="none", sync_shapes=False,
            online=route("wan", pipelines["wan"], clips, frames=5, height=16, width=16, text_max_length=9, **extra),
        )  # fmt: skip
        dc = DataConfig.from_options()
        src = OnlineEncodingSource(*build_parts(dc, {}, "cpu", route="wan"), dc, device="cpu")
        return src.vae, next(iter(src))["latents"]

    mean_vae, mean_latents = first_latents()
    sample_vae, sample_latents = first_latents(sample=True)
    off_vae, off_latents = first_latents(sample=False)
    assert (mean_vae.sample, sample_vae.sample, off_vae.sample) == (False, True, False)
    assert torch.equal(mean_latents, off_latents)  # the default is sample: false
    assert not torch.equal(mean_latents, sample_latents)


# ---------------------------------------------------------------------------------------------- Flux
def test_flux_text_uses_the_tokenizer_max_length_like_automodel(pipelines, log):
    enc = FluxText(OnlineEncoderConfig(route="flux", model=pipelines["flux"]), "cpu")
    assert (enc.t5_len, enc.clip_len) == (12, 7)  # tokenizer.model_max_length of tokenizer_2 / tokenizer
    t5, pooled = enc.encode_flux(PROMPTS)
    assert t5.shape == (3, 12, 16) and pooled.shape == (3, 8)
    assert sum("online encoder loaded" in m for m in log) == 2
    assert any("CLIPTextModel" in m for m in log) and any("T5EncoderModel" in m for m in log)
    assert sum("online encoder first call: FluxText" in m for m in log) == 1
    short = FluxText(
        OnlineEncoderConfig(route="flux", model=pipelines["flux"], t5_max_length=5, clip_max_length=4), "cpu"
    )
    assert short.encode_flux(PROMPTS)[0].shape == (3, 5, 16)
    embeds, mask = enc.encode(PROMPTS)  # the generic call: all-true mask
    assert mask.all() and embeds.shape == (3, 12, 16)


def test_flux_vae_returns_the_posterior_parameters(pipelines):
    vae = FluxVae(OnlineEncoderConfig(route="flux", model=pipelines["flux"]), "cpu")
    mean, logvar = vae.posterior(torch.randn(2, 3, 16, 16))
    assert mean.shape == logvar.shape == (2, 4, 8, 8)
    assert torch.equal(vae.encode(torch.zeros(1, 3, 16, 16)), vae.posterior(torch.zeros(1, 3, 16, 16))[0])


def test_flux_route_through_flux_online_source(pipelines, clips, opts, log):
    from primus.backends.diffusion.diffusers.models.flux.online import (  # noqa: F401
        build_flux_online,
    )

    opts(batch_size=2, prefetch=2, shuffle=False, bucketing="none", sync_shapes=False,
         online=route("flux", pipelines["flux"], clips, size=16))  # fmt: skip
    src = build_flux_online(config={})
    b = next(iter(src))
    assert b["requires_posterior_sampling"] is True
    assert (
        b["mean"].shape == b["logvar"].shape == b["latents"].shape == (2, 4, 8, 8)
    )  # no adapter: latents = mean
    assert b["conditioning"]["encoder_hidden_states"].shape == (2, 12, 16)
    assert b["conditioning"]["pooled_projections"].shape == (2, 8)
    first = [m for m in log if "online source first encode call" in m]
    assert len(first) == 1 and "T5EncoderModel+CLIPTextModel" in first[0] and "t5_len=12" in first[0]
    assert "conditioning.encoder_hidden_states" in first[0]


def test_flux_online_is_registered_and_needs_a_flux_encoder_pair():
    from primus.backends.diffusion.diffusers.models import flux  # noqa: F401
    from primus.backends.diffusion.diffusers.models.flux.online import FluxOnlineSource
    from primus.backends.diffusion.diffusers.trainer.data_source import _SOURCES
    from tests.unit_tests.backends.diffusion.diffusers.data.test_sources import (
        FakeReader,
        FakeText,
        FakeVae,
    )

    assert "flux_online" in _SOURCES
    src = FluxOnlineSource(
        FakeReader([(8, 8, 1)] * 4),
        FakeVae(),
        FakeText(),
        DataConfig(batch_size=2, prefetch=0, bucketing="none", sync_shapes=False),
    )
    with pytest.raises(ValueError, match="posterior"):
        next(iter(src))


def test_flux_online_follows_the_device_the_trainer_hands_it(opts, monkeypatch):
    from primus.backends.diffusion.diffusers.models.flux import online as flux_online
    from tests.unit_tests.backends.diffusion.diffusers.data.test_sources import (
        FakeReader,
        FakeText,
        FakeVae,
    )

    seen = []

    def parts(cfg, config, device, route):
        seen.append(device)
        return FakeReader([(8, 8, 1)] * 4), FakeVae(), FakeText()

    monkeypatch.setattr(flux_online, "build_parts", parts)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)  # a GPU node
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    opts(batch_size=2, prefetch=0, bucketing="none", sync_shapes=False)
    src = flux_online.build_flux_online(config={"device": "cpu"})  # a gloo run on a GPU node
    assert src.device == "cpu" and seen == ["cpu"]


# ---------------------------------------------------------------------------------------------- build_parts
def test_route_mismatch_and_missing_route_are_refused(pipelines, clips, opts):
    opts(online=route("flux", pipelines["flux"], clips))
    with pytest.raises(ValueError, match="needs 'wan'"):
        build_parts(DataConfig(), {}, "cpu", route="wan")
    opts()
    with pytest.raises(ValueError, match="route: wan | flux"):
        build_parts(DataConfig(), {}, "cpu")


def test_a_callable_still_replaces_its_role(pipelines, clips, opts):
    opts(online=route("wan", pipelines["wan"], clips, frames=5, height=16, width=16))
    cfg = DataConfig(vae="tests.unit_tests.backends.diffusion.diffusers.data.test_online_encoders:fake_vae")
    reader, vae, text = build_parts(cfg, {}, "cpu", route="wan")
    assert isinstance(vae, FakeVaeObj) and isinstance(text, WanText) and reader.names[0] == "c0.png"


class FakeVaeObj:
    pass


def fake_vae(config=None, device=None):
    return FakeVaeObj()


def test_text_encoder_device_cpu_is_honoured(pipelines, clips, opts, monkeypatch):
    seen = {}

    class Spy:
        def __init__(self, cfg, device):
            seen["device"] = device

    monkeypatch.setitem(encoders._ROLES["wan"], "text_encoder", Spy)
    monkeypatch.setitem(encoders._ROLES["wan"], "vae", lambda cfg, device: None)
    opts(online=route("wan", pipelines["wan"], clips))
    build_parts(DataConfig(text_encoder_device="cpu", normalize_latents=True), {}, "cuda:0", route="wan")
    assert seen["device"] == "cpu"


def test_media_reader_scales_crops_and_fingerprints(clips):
    r = encoders.MediaReader(clips, clips + "/captions.jsonl", 3, 16, 16, n_clips=2)
    s = r.read(1)
    assert len(r.names) == 2 and r.shapes == [(16, 16, 3)] * 2
    assert s["pixels"].shape == (3, 3, 16, 16) and s["pixels"].min() >= -1 and s["pixels"].max() <= 1
    assert (
        s["prompt"] == "w2 w3"
        and s["video_path"] == "c1.png"
        and r.fingerprint.startswith("media:2:c0.png:c1.png")
    )
    with pytest.raises(FileNotFoundError):
        encoders.MediaReader(clips + "/none", clips + "/captions.jsonl", 1, 8, 8)


def test_media_reader_refuses_a_caption_that_is_not_a_string(tmp_path, clips):
    """A ``null`` caption used to reach the text encoder as the prompt "None"."""
    lines = (tmp_path / "captions.jsonl").read_text().splitlines()
    for bad, shown in ((None, "NoneType"), (5, "int"), (["w1"], "list")):
        rec = {"file": "/orig/c2.png", "caption": bad}
        (tmp_path / "bad.jsonl").write_text("\n".join([*lines[:2], json.dumps(rec), lines[3]]) + "\n")
        with pytest.raises(
            ValueError, match=rf"bad.jsonl line 3 \(/orig/c2.png\): the caption must be a string.*{shown}"
        ):
            encoders.MediaReader(clips, str(tmp_path / "bad.jsonl"), 1, 16, 16)
    (tmp_path / "bad.jsonl").write_text(json.dumps({"file": "/orig/c0.png"}) + "\n")  # no caption key at all
    with pytest.raises(ValueError, match=r"line 1 \(/orig/c0.png\): the caption must be a string"):
        encoders.MediaReader(clips, str(tmp_path / "bad.jsonl"), 1, 16, 16)
    (tmp_path / "bad.jsonl").write_text(json.dumps({"caption": "w1"}) + "\n")
    with pytest.raises(ValueError, match=r"line 1: file must be a string"):
        encoders.MediaReader(clips, str(tmp_path / "bad.jsonl"), 1, 16, 16)
    empty = {"file": "/orig/c0.png", "caption": ""}  # an empty caption is a caption
    (tmp_path / "ok.jsonl").write_text(json.dumps(empty) + "\n")
    assert encoders.MediaReader(clips, str(tmp_path / "ok.jsonl"), 1, 16, 16).read(0)["prompt"] == ""


def test_the_online_source_refuses_a_prompt_that_is_not_a_string(opts):
    from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource

    class Reader:
        shapes = [(16, 16, 1)] * 2

        def read(self, i):
            return {"pixels": torch.zeros(3, 1, 16, 16), "prompt": [None, "w1"][i], "video_path": f"v{i}.png"}

    class Vae:
        def encode(self, pixels):
            return torch.zeros(pixels.shape[0], 4, 1, 2, 2)

    class Text:
        def encode(self, prompts):
            raise AssertionError("the prompts must be refused before they are encoded")

    opts(batch_size=2, prefetch=0, shuffle=False, bucketing="none", sync_shapes=False)
    src = OnlineEncodingSource(Reader(), Vae(), Text(), DataConfig.from_options(), device="cpu")
    with pytest.raises(ValueError, match=r"sample 0 \(v0.png\) has a prompt that is not a string: NoneType"):
        next(iter(src))


def _media(root, names, captions):
    """A directory of one tiny PNG per name and its captions file; returns the reader."""
    import numpy as np
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    with open(root / "captions.jsonl", "w") as f:
        for n, c in zip(names, captions):
            Image.fromarray(np.full((20, 30, 3), 9, dtype=np.uint8)).save(root / n)
            f.write(json.dumps({"file": f"/orig/{n}", "caption": c}) + "\n")
    return encoders.MediaReader(str(root), str(root / "captions.jsonl"), 1, 16, 16)


def test_a_file_replaced_under_the_same_name_keeps_the_media_reader_fingerprint(tmp_path):
    """The documented limit of the resume check: names and captions are hashed, pixels are not, so a file whose pixels
    were replaced under the same name is not detected."""
    import numpy as np
    from PIL import Image

    names, caps = [f"c{i}.png" for i in range(3)], [f"w{i}" for i in range(3)]
    before = _media(tmp_path / "a", names, caps)
    old_pixels = before._load(1)
    Image.fromarray(np.full((20, 30, 3), 200, dtype=np.uint8)).save(tmp_path / "a" / "c1.png")
    after = encoders.MediaReader(str(tmp_path / "a"), str(tmp_path / "a" / "captions.jsonl"), 1, 16, 16)
    assert not torch.equal(old_pixels, after._load(1))  # the pixels did change
    assert after.fingerprint == before.fingerprint


def test_the_media_reader_fingerprint_follows_every_name_and_caption(tmp_path, opts):
    """The fingerprint held the file count, the first and last names and the size, so a resume was accepted after every
    caption changed or after a file in the middle was renamed or replaced."""
    from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource

    names = [f"c{i}.png" for i in range(5)]
    caps = [f"w{i}" for i in range(5)]
    base = _media(tmp_path / "a", names, caps)
    assert _media(tmp_path / "same", names, caps).fingerprint == base.fingerprint  # deterministic
    changed = {
        "every caption changed": _media(tmp_path / "b", names, [f"w{i + 7}" for i in range(5)]),
        "one middle caption changed": _media(
            tmp_path / "c", names, [caps[0], caps[1], "w9", caps[3], caps[4]]
        ),
        "a middle file renamed": _media(tmp_path / "d", [*names[:2], "c2x.png", *names[3:]], caps),
        "one renamed and another replaced": _media(
            tmp_path / "e", [names[0], "n1.png", names[2], "n3.png", names[4]], caps
        ),
        "the last file renamed": _media(tmp_path / "f", [*names[:4], "c9.png"], caps),
    }
    for what, reader in changed.items():
        assert reader.fingerprint != base.fingerprint, what
    assert base.fingerprint.startswith("media:5:c0.png:c4.png:") and base.fingerprint.endswith(":16x16x1")

    # a saved data state is refused by a source over other captions
    class Vae:
        def encode(self, pixels):
            return pixels

    class Text:
        def encode(self, prompts):
            raise AssertionError("not used")

    opts(batch_size=1, prefetch=0, shuffle=False, bucketing="none", sync_shapes=False)
    cfg = DataConfig.from_options()
    saved = OnlineEncodingSource(base, Vae(), Text(), cfg, device="cpu").state_dict()
    same = OnlineEncodingSource(_media(tmp_path / "same", names, caps), Vae(), Text(), cfg, device="cpu")
    same.load_state_dict(saved)
    other = OnlineEncodingSource(changed["every caption changed"], Vae(), Text(), cfg, device="cpu")
    with pytest.raises(ValueError, match="fingerprint"):
        other.load_state_dict(saved)


def test_the_media_reader_logs_unmatched_files_and_captions_and_refuses_duplicate_base_names(tmp_path, log):
    """Files without a caption and captions without a file were dropped without a word, and a second caption with the
    same base name (``/other/c0.png``) silently replaced the first."""
    import numpy as np
    from PIL import Image

    for i in range(5):
        Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(tmp_path / f"c{i}.png")
    entries = [{"file": f"/orig/c{i}.png", "caption": f"w{i}"} for i in range(4)]
    entries += [{"file": "/orig/gone1.png", "caption": "w8"}, {"file": "/orig/gone2.png", "caption": "w9"}]
    path = tmp_path / "caps.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    reader = encoders.MediaReader(str(tmp_path), str(path), 1, 16, 16)
    assert reader.names == ["c0.png", "c1.png", "c2.png", "c3.png"]
    (line,) = [m for m in log if "online reader" in m]
    assert "5 media files and 6 captions, 4 matched" in line
    assert (
        "1 files without a caption (c4.png)" in line
        and "2 captions without a file (gone1.png, gone2.png)" in line
    )
    log.clear()
    path.write_text("\n".join(json.dumps(e) for e in entries[:4]) + "\n")  # four captions, five files
    encoders.MediaReader(str(tmp_path), str(path), 1, 16, 16)
    assert "1 files without a caption (c4.png) and 0 captions without a file are not used" in log[0]
    log.clear()
    path.write_text(
        "\n".join(json.dumps(e) for e in entries[:4])
        + "\n"
        + json.dumps({"file": "/orig/c4.png", "caption": "w4"})
        + "\n"
    )
    encoders.MediaReader(str(tmp_path), str(path), 1, 16, 16)
    assert log == []  # everything matched: nothing to say
    # two captions with one base name
    dup = [*entries[:3], {"file": "/other/c0.png", "caption": "another"}]
    path.write_text("\n".join(json.dumps(e) for e in dup) + "\n")
    with pytest.raises(
        ValueError, match=r"line 4 \(/other/c0.png\) and line 1 have the same base name 'c0.png'"
    ):
        encoders.MediaReader(str(tmp_path), str(path), 1, 16, 16)


def test_announce_falls_back_to_logging(monkeypatch, caplog):
    import primus.core.utils.module_utils as mu

    def boom(msg):
        raise RuntimeError("logger not initialised")

    monkeypatch.setattr(mu, "log_rank_0", boom)
    with caplog.at_level("INFO"):
        online.announce("hello encoders")
    assert "hello encoders" in caplog.text


# ---------------------------------------------------------------------------------------------- AutoModel calls (restated, not imported)
def test_flux_text_restates_the_automodel_processor_calls(pipelines):
    """AutoModel ``FluxProcessor.encode_text`` (tools/diffusion/processors/flux.py), re-stated on the same components:
    tokenizer ``model_max_length`` padding, T5 last hidden state, CLIP pooled output."""
    enc = FluxText(OnlineEncoderConfig(route="flux", model=pipelines["flux"]), "cpu")
    t5, pooled = enc.encode_flux(PROMPTS)
    for i, p in enumerate(PROMPTS):  # AutoModel encodes one prompt at a time
        ct = enc.clip_tok(
            p,
            padding="max_length",
            max_length=enc.clip_tok.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        co = enc.clip(ct.input_ids, output_hidden_states=True)
        tt = enc.t5_tok(
            p,
            padding="max_length",
            max_length=enc.t5_tok.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        to = enc.t5(tt.input_ids, output_hidden_states=False)
        torch.testing.assert_close(pooled[i], co.pooler_output[0])
        torch.testing.assert_close(t5[i], to.last_hidden_state[0])


def test_wan_text_restates_the_automodel_processor_calls(pipelines):
    """AutoModel ``WanProcessor.encode_text``: clean, tokenize to MAX_SEQUENCE_LENGTH, encode with the mask, trim to the
    prompt length, zero-pad back."""
    L = 9
    enc = WanText(OnlineEncoderConfig(route="wan", model=pipelines["wan"], text_max_length=L), "cpu")
    got, _ = enc.encode(PROMPTS)
    for i, p in enumerate(PROMPTS):
        x = enc.tok(
            prompt_clean(p),
            max_length=L,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        n = int(x["attention_mask"].gt(0).sum())
        h = enc.enc(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state[0][:n]
        ref = torch.cat([h, h.new_zeros(L - n, h.size(1))])
        torch.testing.assert_close(got[i], ref)


def test_flux_online_batch_with_the_conditioning_adapter(pipelines, clips, opts):
    from primus.backends.diffusion.diffusers.models.flux.conditioning import (
        FluxConditioningAdapter,
    )
    from primus.backends.diffusion.diffusers.models.flux.online import FluxOnlineSource

    opts(
        batch_size=2,
        prefetch=0,
        bucketing="none",
        sync_shapes=False,
        shuffle=False,
        online=route("flux", pipelines["flux"], clips, size=16),
    )
    cfg = OnlineEncoderConfig.from_options()
    adapter = FluxConditioningAdapter(
        lambda m: m * 2, lambda m: m.flatten(2).transpose(1, 2), text_dim=16, pooled_dim=8
    )
    reader, vae, text = build_parts(
        DataConfig(batch_size=2, prefetch=0, bucketing="none", sync_shapes=False, shuffle=False),
        {},
        "cpu",
        route="flux",
    )
    b = next(
        iter(
            FluxOnlineSource(
                reader,
                vae,
                text,
                DataConfig(batch_size=2, prefetch=0, bucketing="none", sync_shapes=False, shuffle=False),
                adapter=adapter,
            )
        )
    )
    assert cfg.route == "flux"
    torch.testing.assert_close(
        b["latents"], (b["mean"] * 2).flatten(2).transpose(1, 2)
    )  # packed, normalized mean
    assert set(b["conditioning"]) == {"encoder_hidden_states", "pooled_projections"}


# ---------------------------------------------------------------------------------------------- review fixes
def test_wan_route_refuses_unnormalized_latents(pipelines, clips, opts):
    opts(online=route("wan", pipelines["wan"], clips))
    with pytest.raises(ValueError, match="normalize_latents: true"):
        build_parts(DataConfig(), {}, "cpu", route="wan")
    opts(online=route("wan", pipelines["wan"], clips), normalize_latents=True)
    build_parts(DataConfig(normalize_latents=True), {}, "cpu", route="wan")


def test_each_route_refuses_the_options_of_the_other_route():
    """``route: flux`` used to accept (and ignore) the Wan reader and text keys, ``route: wan`` the FLUX ones."""
    flux_ok = {
        "t5_max_length": 256,
        "clip_max_length": 77,
        "size": 16,
        "text_encoder_2_path": "/t5",
        "tokenizer_2_path": "/t5",
    }
    wan_ok = {"text_max_length": 100, "frames": 5, "height": 16, "width": 32, "sample": True}
    shared = {"model": "m", "vae_path": "/v", "text_encoder_path": "/t", "tokenizer_path": "/k", "vae_dtype": "fp32",
              "text_dtype": "bf16", "clips_dir": "/c", "captions": "/c.jsonl", "n_clips": 2}  # fmt: skip
    for kind, own, other in (("wan", wan_ok, flux_ok), ("flux", flux_ok, wan_ok)):
        cfg = OnlineEncoderConfig.from_mapping(
            {"route": kind, **shared, **{k: v for k, v in own.items() if k != "sample" or kind == "wan"}}
        )
        assert cfg.route == kind and cfg.n_clips == 2
        for key, value in other.items():
            with pytest.raises(
                ValueError, match=rf"option\(s\) {key} are for route: {'flux' if kind == 'wan' else 'wan'};"
            ):
                OnlineEncoderConfig.from_mapping({"route": kind, key: value})
    with pytest.raises(
        ValueError, match=r"option\(s\) frames, height are for route: wan; route: flux does not read them"
    ):
        OnlineEncoderConfig.from_mapping({"route": "flux", "height": 480, "frames": 81})
    with pytest.raises(ValueError, match="unknown"):  # a misspelt name is still reported as unknown
        OnlineEncoderConfig.from_mapping({"route": "flux", "hight": 480})


def test_sizes_must_be_positive_and_wan_frames_4k_plus_1():
    for kind, keys in (
        ("wan", ("text_max_length", "frames", "height", "width")),
        ("flux", ("t5_max_length", "clip_max_length", "size")),
    ):
        for k in keys:
            with pytest.raises(ValueError, match=rf"{k} must be an integer >= 1"):
                OnlineEncoderConfig.from_mapping({"route": kind, k: 0})
    assert OnlineEncoderConfig.from_mapping({"route": "flux", "n_clips": 0}).n_clips == 0
    with pytest.raises(ValueError, match="4k"):
        OnlineEncoderConfig.from_mapping({"route": "wan", "frames": 80})


def test_reader_sizes_must_be_multiples_of_16():
    for route_name, k in (("wan", "height"), ("wan", "width"), ("flux", "size")):
        with pytest.raises(ValueError, match=f"{k} must be a multiple of 16"):
            OnlineEncoderConfig.from_mapping({"route": route_name, k: 850})
    c = OnlineEncoderConfig.from_mapping({"route": "wan", "height": 480, "width": 832})
    assert (c.height, c.width) == (480, 832)
    assert OnlineEncoderConfig.from_mapping({"route": "flux", "size": 16}).size == 16


def test_route_is_not_checked_when_callables_replace_every_role(opts, pipelines, clips):
    opts(online=route("flux", pipelines["flux"], clips))
    spec = "tests.unit_tests.backends.diffusion.diffusers.data.test_online_encoders:fake_vae"
    build_parts(DataConfig(reader=spec, vae=spec, text_encoder=spec), {}, "cpu", route="wan")


def test_flux_online_takes_prompt_dropout_through_the_route(pipelines, clips, opts, tmp_path):
    """``prompt_dropout`` on the real tiny encoders: it needs ``empty_encodings_path`` (the same options as
    ``flux_precomputed``), and a dropped sample's T5 and CLIP encodings are the empty-prompt ones."""
    import numpy as np

    from primus.backends.diffusion.diffusers.models.flux.online import build_flux_online

    opts(prompt_dropout=0.1, online=route("flux", pipelines["flux"], clips, size=16))
    with pytest.raises(ValueError, match="needs primus_diffusion_data.empty_encodings_path"):
        build_flux_online(config={})
    np.save(tmp_path / "t5_empty.npy", np.full((1, 12, 16), -7.0, dtype=np.float16))
    np.save(tmp_path / "clip_empty.npy", np.full((1, 8), -3.0, dtype=np.float16))
    opts(
        batch_size=2, prefetch=0, shuffle=False, bucketing="none", sync_shapes=False,
        prompt_dropout=0.999, empty_encodings_path=str(tmp_path),
        online=route("flux", pipelines["flux"], clips, size=16),
    )  # fmt: skip
    b = next(iter(build_flux_online(config={"training_seed": 1})))
    assert (b["conditioning"]["encoder_hidden_states"] == -7).all()  # every sample of this batch was dropped
    assert (b["conditioning"]["pooled_projections"] == -3).all()
    assert b["mean"].shape == (2, 4, 8, 8)  # the image side is untouched


def test_the_online_section_is_checked_at_setup(opts):
    """``validate_for_run`` (the trainer calls it at setup) runs the checks of ``build_parts`` that need no model: a bad
    section, a route the source cannot use and a Wan route without normalization fail there, not after the model loads.
    """
    from primus.backends.diffusion.diffusers.data.encoders import validate_for_run

    opts(online={"route": "flux", "sample": True})
    with pytest.raises(ValueError, match="sample are for route: wan"):
        validate_for_run({"source": "flux_online"})
    opts(online={"route": "flux"})
    with pytest.raises(ValueError, match="route is 'flux' but this data source needs 'wan'"):
        validate_for_run({"source": "online"})
    opts(online={"route": "wan"})
    with pytest.raises(ValueError, match="normalize_latents: true"):
        validate_for_run({"source": "online"})
    opts(online={"route": "wan"}, normalize_latents=True)
    validate_for_run({"source": "online"})
    opts(online={"route": "flux"})
    validate_for_run({"source": "flux_online"})
    opts(
        online={"route": "flux", "sample": True}
    )  # a source that does not read the section does not check it
    validate_for_run({"source": "latents"})


def test_the_online_source_refuses_a_prompt_dropout_it_would_ignore(opts):
    """Only ``flux_online`` reads ``prompt_dropout``. Once the Flux data module has declared the key, the generic
    ``online`` source accepted it and dropped no sample: it is refused at setup and at build, naming ``flux_online``.
    A rate of 0 sets nothing, and ``flux_online`` keeps the key."""
    from primus.backends.diffusion.diffusers.data.encoders import validate_for_run
    from primus.backends.diffusion.diffusers.data.register import build_online

    spec = "tests.unit_tests.backends.diffusion.diffusers.data.test_online_encoders:fake_vae"
    for section in (
        {"online": {"route": "wan"}, "normalize_latents": True},
        {"reader": spec, "vae": spec, "text_encoder": spec},  # callables in every role: the route is not read
    ):
        opts(prompt_dropout=0.25, **section)
        with pytest.raises(ValueError, match="flux_online"):
            validate_for_run({"source": "online"})
        with pytest.raises(ValueError, match="flux_online"):
            build_online(config={})
        opts(prompt_dropout=0.0, **section)
        validate_for_run({"source": "online"})
    opts(prompt_dropout=0.25, online={"route": "flux"})
    validate_for_run({"source": "flux_online"})
    validate_for_run({"source": "latents"})  # a source that does not read the section does not check it


def test_the_trainer_checks_the_online_section_before_the_model_is_built(fresh_options):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    components.load_all()
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {"name": "wan", "impl": "diffusers", "config": {}},
            "training": {"steps": 1, "output_dir": "unused"},
            "data": {"source": "online"},
            "primus_diffusion_data": {"online": {"route": "flux", "sample": True}},
        }
    )
    with pytest.raises(ValueError, match="sample are for route: wan"):
        DiffusersTrainer._validate_run_options(builder.finalize())


def test_vae_first_call_lines(pipelines, log):
    FluxVae(OnlineEncoderConfig(route="flux", model=pipelines["flux"]), "cpu").posterior(
        torch.zeros(1, 3, 16, 16)
    )
    WanVae(OnlineEncoderConfig(route="wan", model=pipelines["wan"]), "cpu").encode(
        torch.zeros(1, 3, 5, 16, 16)
    )
    assert any("first call: FluxVae" in m for m in log) and any("first call: WanVae" in m for m in log)


# ------------------------------------------------------------------------------------ strict loading
_COMPONENTS = [
    ("wan", "vae", WanVae, "AutoencoderKLWan"),
    ("wan", "text_encoder", WanText, "UMT5EncoderModel"),
    ("flux", "vae", FluxVae, "AutoencoderKL"),
    ("flux", "text_encoder", FluxText, "CLIPTextModel"),
    ("flux", "text_encoder_2", FluxText, "T5EncoderModel"),
]


def _damaged_pipeline(pipelines, tmp_path, kind, role, how):
    """A copy of the tiny pipeline whose ``role`` weights lack one tensor (``how="missing"``) or carry one the model has
    no parameter for (``"extra"``); returns ``(pipeline dir, the key)``."""
    from safetensors.torch import load_file, save_file

    dst = tmp_path / kind
    shutil.copytree(pipelines[kind], dst)
    (weights,) = (dst / role).glob("*.safetensors")
    tensors = load_file(str(weights))
    if how == "missing":
        key = sorted(k for k in tensors if "embed_tokens" not in k and k != "shared.weight")[-1]
        del tensors[key]
    else:
        key = "not_a_weight.bias"
        tensors[key] = torch.zeros(2)
    save_file(tensors, str(weights), metadata={"format": "pt"})
    return str(dst), key


@pytest.mark.parametrize("how", ["missing", "extra"])
@pytest.mark.parametrize("kind,role,builder,cls_name", _COMPONENTS)
def test_a_component_checkpoint_with_other_keys_than_the_model_is_refused(
    pipelines, tmp_path, kind, role, builder, cls_name, how
):
    pipe, key = _damaged_pipeline(pipelines, tmp_path, kind, role, how)
    with pytest.raises(ValueError, match="does not match") as err:
        builder(OnlineEncoderConfig(route=kind, model=pipe), "cpu")
    msg = str(err.value)
    assert key in msg and cls_name in msg and f"/{role}" in msg  # the key, the model class and the subfolder
    assert f"online.{role}_path" in msg
    assert ("the checkpoint lacks" if how == "missing" else "the model lacks") in msg


def test_the_component_path_is_named_in_the_refusal_when_it_is_given_explicitly(pipelines, tmp_path):
    pipe, key = _damaged_pipeline(pipelines, tmp_path, "wan", "vae", "missing")
    cfg = OnlineEncoderConfig(route="wan", vae_path=pipe + "/vae")
    with pytest.raises(ValueError, match="does not match") as err:
        WanVae(cfg, "cpu")
    assert key in str(err.value) and pipe + "/vae" in str(err.value)


def _sharded_copy(pipelines, tmp_path, kind, role, builder_cls):
    """A copy of the tiny pipeline's ``role`` checkpoint saved in small shards, with one shard lacking a tensor that the
    index still lists; returns ``(pipeline dir, the key)``."""
    from safetensors.torch import load_file, save_file

    dst = tmp_path / "sharded" / kind
    model = builder_cls.from_pretrained(pipelines[kind], subfolder=role)
    model.save_pretrained(dst / role, max_shard_size="3KB")
    (index,) = (dst / role).glob("*.index.json")
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    assert len(shards) >= 2
    for name in reversed(shards):  # the last shard that holds a tensor other than a (tied) embedding
        tensors = load_file(str(dst / role / name))
        keys = sorted(k for k in tensors if "embed" not in k and k != "shared.weight")
        if keys:
            break
    key = keys[-1]
    del tensors[key]
    save_file(tensors, str(dst / role / name), metadata={"format": "pt"})
    return str(dst), key


_BUILDER_CLASSES = {
    "AutoencoderKLWan": "diffusers",
    "UMT5EncoderModel": "transformers",
    "AutoencoderKL": "diffusers",
    "CLIPTextModel": "transformers",
    "T5EncoderModel": "transformers",
}


@pytest.mark.parametrize("kind,role,builder,cls_name", _COMPONENTS)
def test_a_sharded_checkpoint_whose_shard_lacks_a_tensor_of_its_index_is_refused(
    pipelines, tmp_path, kind, role, builder, cls_name
):
    """Diffusers takes the key lists of a sharded checkpoint from its index: a tensor that the index lists and the shard
    lacks shows in no list and stays on the meta device, so the encoder would fail at its first device move instead of
    at the load (or, for a text encoder whose own check lists it as missing, be refused already by the key lists).
    """
    import importlib

    cls = getattr(importlib.import_module(_BUILDER_CLASSES[cls_name]), cls_name)
    pipe, key = _sharded_copy(pipelines, tmp_path, kind, role, cls)
    with pytest.raises(ValueError, match="does not match") as err:
        encoders._load_strict(cls, OnlineEncoderConfig(route=kind, model=pipe), role, role)
    assert key in str(err.value) and cls_name in str(err.value)
    # a VAE (diffusers) is found on the meta device; a text encoder (transformers) is found by its own key lists
    assert ("meta device" if "Autoencoder" in cls_name else "the checkpoint lacks") in str(err.value)


def test_a_key_that_diffusers_kept_at_its_initial_value_is_refused(pipelines, tmp_path):
    """With ``ignore_mismatched_sizes`` diffusers keeps the model's own value for a key whose shape differs and lists it
    in ``mismatched_keys`` (no warning-free load): the encoder would run with a random weight."""
    from diffusers import AutoencoderKL
    from safetensors.torch import load_file, save_file

    dst = tmp_path / "mismatch"
    shutil.copytree(pipelines["flux"], dst)
    (weights,) = (dst / "vae").glob("*.safetensors")
    tensors = load_file(str(weights))
    key = sorted(k for k in tensors if k.endswith("conv_in.bias"))[0]
    tensors[key] = torch.zeros(tensors[key].numel() + 1)
    save_file(tensors, str(weights), metadata={"format": "pt"})
    cfg = OnlineEncoderConfig(route="flux", model=str(dst))
    with pytest.raises(ValueError, match="does not match") as err:
        encoders._load_strict(AutoencoderKL, cfg, "vae", "vae", ignore_mismatched_sizes=True)
    assert key in str(err.value) and "whose shape differs" in str(err.value)


@pytest.mark.parametrize("keys", ["encoder.embed_tokens.weight", "shared.weight"])
@pytest.mark.parametrize(
    "kind,role,cls_name",
    [("wan", "text_encoder", "UMT5EncoderModel"), ("flux", "text_encoder_2", "T5EncoderModel")],
)
def test_a_t5_checkpoint_that_names_its_embedding_either_way_loads(
    pipelines, tmp_path, kind, role, cls_name, keys
):
    """The embedding is tied (``shared`` and ``encoder.embed_tokens``): a checkpoint that stores it under only one of the
    two names has no missing key, and the loaded embedding is the stored one."""
    import importlib

    from safetensors.torch import load_file, save_file

    dst = tmp_path / kind
    shutil.copytree(pipelines[kind], dst)
    (weights,) = (dst / role).glob("*.safetensors")
    tensors = load_file(str(weights))
    embedding = tensors.get("shared.weight", tensors.get("encoder.embed_tokens.weight"))
    tensors = {k: v for k, v in tensors.items() if k not in ("shared.weight", "encoder.embed_tokens.weight")}
    tensors[keys] = embedding.clone()
    save_file(tensors, str(weights), metadata={"format": "pt"})
    cls = getattr(importlib.import_module("transformers"), cls_name)
    model = encoders._load_strict(cls, OnlineEncoderConfig(route=kind, model=str(dst)), role, role)
    assert torch.equal(model.shared.weight, embedding) and not model.shared.weight.is_meta
    # the forward reads ``encoder.embed_tokens``, which holds the stored embedding only through the tie
    assert torch.equal(model.encoder.embed_tokens.weight, embedding)
    assert not model.encoder.embed_tokens.weight.is_meta
