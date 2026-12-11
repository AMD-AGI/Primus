###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``synthetic_latents`` source: shapes and token counts, determinism per (seed, rank, step), resume position,
validation, no IO."""

import builtins
import inspect

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.data import register  # noqa: E402,F401
from primus.backends.diffusion.diffusers.data.config import (  # noqa: E402
    SECTION,
    DataConfig,
)
from primus.backends.diffusion.diffusers.data.synthetic import (  # noqa: E402
    KEY,
    SyntheticConfig,
    SyntheticLatentsSource,
    validate_for_run,
)
from primus.backends.diffusion.diffusers.models.flux.conditioning import (  # noqa: E402
    FluxConditioningAdapter,
)
from primus.backends.diffusion.diffusers.models.wan.conditioning import (  # noqa: E402
    WanConditioningAdapter,
)
from primus.backends.diffusion.diffusers.trainer.data_source import (  # noqa: E402
    build_data_source,
)

WAN = dict(latent_c=16, latent_t=8, latent_h=60, latent_w=104, text_len=512, text_dim=4096)
FLUX = dict(latent_c=16, latent_h=32, latent_w=32, text_len=256, text_dim=4096, pooled_dim=768)
SMALL = dict(latent_c=4, latent_t=3, latent_h=8, latent_w=8, text_len=5, text_dim=6)


def _pack(x):  # the 2 x 2 packing of the Flux model, [B, C, H, W] -> [B, H/2 * W/2, 4C]
    b, c, h, w = x.shape
    return x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, h // 2 * w // 2, c * 4)


def _flux_adapter():
    return FluxConditioningAdapter(lambda m: m, _pack)


def _source(shape=SMALL, batch=2, seed=0, rank=0, size=1, adapter=None, device=None, **extra):
    return SyntheticLatentsSource(
        SyntheticConfig(**shape, **extra),
        DataConfig(batch_size=batch, seed=seed),
        rank,
        size,
        adapter,
        device,
    )


def _same(a, b):
    return torch.equal(a["latents"], b["latents"]) and all(
        torch.equal(a["conditioning"][k], b["conditioning"][k]) for k in a["conditioning"]
    )


# ------------------------------------------------------------------------------------------ shapes and tokens
@pytest.mark.parametrize("t,tokens", [(8, 12480), (24, 37440)])
def test_wan_14b_cells_give_the_pam_token_counts(t, tokens):
    cfg = SyntheticConfig(**{**WAN, "latent_t": t})
    assert cfg.tokens_per_sample() == tokens
    src = _source({**WAN, "latent_t": t}, batch=1, adapter=WanConditioningAdapter(512, 4096))
    batch = next(iter(src))
    b, c, lt, h, w = batch["latents"].shape
    assert (b, c, lt, h, w) == (1, 16, t, 60, 104)
    assert batch["conditioning"]["encoder_hidden_states"].shape == (1, 512, 4096)
    # the transformer's patch embedding is (1, 2, 2): the sequence the model sees is the token count
    from diffusers import WanTransformer3DModel

    patch = inspect.signature(WanTransformer3DModel.__init__).parameters["patch_size"].default
    assert patch == (1, 2, 2)
    assert (lt // patch[0]) * (h // patch[1]) * (w // patch[2]) == tokens


def test_wan_batch_has_the_latents_layout_and_dtype():
    src = _source(batch=3, adapter=WanConditioningAdapter(5, 6))
    batch = next(iter(src))
    assert batch["latents"].shape == (3, 4, 3, 8, 8) and batch["latents"].dtype == torch.bfloat16
    assert batch["conditioning"]["encoder_hidden_states"].shape == (3, 5, 6)
    assert batch["bucket"] == (64, 64, 9)


def test_flux_schnell_256_mbs32_layout():
    cfg = SyntheticConfig(**FLUX)
    assert cfg.tokens_per_sample() == 256  # image tokens; with 256 text tokens, 512 per sample
    batch = next(iter(_source(FLUX, batch=32, adapter=_flux_adapter())))
    assert batch["mean"].shape == batch["logvar"].shape == (32, 16, 32, 32)
    assert batch["latents"].shape == (32, 256, 64)
    cond = batch["conditioning"]
    assert cond["encoder_hidden_states"].shape == (32, 256, 4096) and cond["pooled_projections"].shape == (
        32,
        768,
    )
    assert batch["requires_posterior_sampling"] is True


def test_flux_layout_needs_a_conditioning_adapter_and_matching_widths():
    with pytest.raises(ValueError, match="conditioning adapter"):
        _source(FLUX, adapter=None)
    with pytest.raises(ValueError, match="text_dim"):
        _source({**FLUX, "text_dim": 1024}, adapter=_flux_adapter())


# ------------------------------------------------------------------------------------------ determinism
def test_same_seed_rank_step_gives_the_same_bytes():
    a = _source(per_step=True, seed=3, rank=1, size=2)
    b = _source(per_step=True, seed=3, rank=1, size=2)
    ia, ib = iter(a), iter(b)
    for _ in range(3):
        assert _same(next(ia), next(ib))


def test_seed_rank_and_step_each_change_the_batch():
    base = _source(per_step=True, seed=3, rank=0, size=2)
    ref = [next(i) for i in [iter(base)] for _ in range(2)]
    other_seed = next(iter(_source(per_step=True, seed=4, rank=0, size=2)))
    other_rank = next(iter(_source(per_step=True, seed=3, rank=1, size=2)))
    assert not _same(ref[0], other_seed) and not _same(ref[0], other_rank) and not _same(ref[0], ref[1])


def test_reuse_mode_repeats_one_batch_per_rank_and_ranks_differ():
    a = _source(seed=1, rank=0, size=2)
    it = iter(a)
    first, second = next(it), next(it)
    assert _same(first, second)
    assert not _same(first, next(iter(_source(seed=1, rank=1, size=2))))
    # shared tensors, but a fresh dict per step: a consumer adding keys does not leak into the next batch
    first["extra"] = 1
    assert "extra" not in second


def test_batch_at_is_pure_in_the_step():
    s = _source(per_step=True)
    assert _same(s.batch_at(5), s.batch_at(5)) and not _same(s.batch_at(5), s.batch_at(6))


# ------------------------------------------------------------------------------------------ resume
def test_resume_continues_at_the_position_exactly():
    ref = _source(per_step=True, seed=9)
    it = iter(ref)
    batches = [next(it) for _ in range(6)]
    first = _source(per_step=True, seed=9)
    it = iter(first)
    for _ in range(4):
        next(it)
    state = first.state_dict()
    assert state["step"] == 4
    resumed = _source(per_step=True, seed=9)
    resumed.load_state_dict(state)
    it = iter(resumed)
    assert _same(next(it), batches[4]) and _same(next(it), batches[5])
    skipper = _source(per_step=True, seed=9)
    assert skipper.skip(4) == 4 and _same(next(iter(skipper)), batches[4])


@pytest.mark.parametrize(
    "kw",
    [
        dict(seed=1),
        dict(rank=1, size=2),
        dict(batch=4),
        dict(shape={**SMALL, "text_len": 7}),
        dict(per_step=True),
    ],
)
def test_resume_refuses_a_state_from_another_configuration(kw):
    state = _source().state_dict()
    with pytest.raises(ValueError, match="does not match"):
        _source(**kw).load_state_dict(state)


# ------------------------------------------------------------------------------------------ no IO
def test_no_file_io_while_building_and_iterating(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the synthetic source must not touch files")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(torch, "load", refuse)
    src = _source(per_step=True, adapter=WanConditioningAdapter(5, 6))
    it = iter(src)
    next(it), next(it)
    src.close()


# ------------------------------------------------------------------------------------------ options
def test_options_are_declared_and_build_through_the_registry(fresh_options):
    fresh_options.load({SECTION: {"batch_size": 2, "seed": 5, "synthetic": dict(SMALL)}})
    fresh_options.validate()
    src = build_data_source("synthetic_latents", model=None, config={"dp_rank": 1, "dp_size": 2})
    assert isinstance(src, SyntheticLatentsSource) and src.dp_rank == 1 and src.cfg.batch_size == 2
    assert next(iter(src))["latents"].shape == (2, 4, 3, 8, 8)


@pytest.mark.parametrize(
    "bad,match",
    [
        (None, "needs"),  # no shape: refuses instead of guessing
        ({k: v for k, v in SMALL.items() if k != "text_dim"}, "text_dim"),
        ({**SMALL, "latent_x": 1}, "unknown"),
        ({**SMALL, "latent_h": 7}, "even"),
        ({**SMALL, "latent_c": 0}, ">= 1"),
        ({**SMALL, "latent_c": True}, "integer"),
        ({**SMALL, "latent_c": "4"}, "integer"),
        ({**SMALL, "per_step": "yes"}, "true or false"),
        ({**SMALL, "device_resident": 1}, "true or false"),
        ({**SMALL, "device_resident": True, "per_step": True}, "needs per_step: false"),
        ({k: v for k, v in SMALL.items() if k != "latent_t"}, "latent_t is required"),
        ({**SMALL, "pooled_dim": 8}, "image layout"),
        ("16x8", "mapping"),
    ],
)
def test_shape_validation(fresh_options, bad, match):
    fresh_options.load({SECTION: {"synthetic": bad} if bad is not None else {}})
    with pytest.raises(ValueError, match=match):
        SyntheticConfig.from_options()


def test_run_validation_ties_the_mapping_to_the_source(fresh_options):
    fresh_options.load({SECTION: {"synthetic": dict(SMALL)}})
    validate_for_run({"source": "synthetic_latents"})
    with pytest.raises(ValueError, match=f"{KEY} is only read by data.source"):
        validate_for_run({"source": "latents"})
    fresh_options.load({})
    validate_for_run({"source": "latents"})
    with pytest.raises(ValueError, match="needs"):
        validate_for_run({"source": "synthetic_latents"})


# ------------------------------------------------------------------------------------------ shipped examples
def _bench_examples():
    from pathlib import Path

    root = Path(__file__).resolve().parents[6]
    files = sorted((root / "examples/diffusion/configs/MI355X").glob("*_diffusers-*synthetic*.yaml"))
    files += sorted((root / "examples/diffusion/configs/MI355X").glob("*_diffusers-pretrain-bench.yaml"))
    return files


TOKENS = {
    "12480tok": 12480,
    "37440tok": 37440,
    "75600tok": 75600,
    "480p29f": 12480,
    "flux.1_schnell_t2i_diffusers-synthetic": 256,
}


def test_bench_examples_exist():
    assert len(_bench_examples()) == 6


@pytest.mark.parametrize("path", _bench_examples(), ids=lambda p: p.name)
def test_bench_examples_validate_and_give_the_documented_shapes(path, tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers import components, models, options
    from primus.backends.diffusion.diffusers.args import validate_public_keys
    from primus.backends.diffusion.diffusers.metrics.register import MetricsCallback
    from primus.backends.diffusion.diffusion_adapter import DiffusionAdapter
    from primus.core.config.primus_config import get_module_config, load_primus_config

    monkeypatch.setenv("PRIMUS_WORKSPACE", str(tmp_path))
    # OUTPUT_DIR has a default under ./output; an explicit value wins
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    default = get_module_config(load_primus_config(path), "pre_trainer").params
    assert str(
        default.training.output_dir if hasattr(default, "training") else default["training"]["output_dir"]
    ).startswith("./output/")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "run"))
    params = get_module_config(load_primus_config(path), "pre_trainer").params
    args = DiffusionAdapter().convert_config(params)
    models.load_all()
    components.load_all()
    validate_public_keys(args.sections)
    options.validate()
    validate_for_run(args.sections["data"])
    MetricsCallback().on_setup(SimpleNamespace(backend_args=args))
    # measurement runs: no final checkpoint / export, no resume, output_dir from OUTPUT_DIR
    assert args.sections["checkpoint"] == {"resume": False, "final_save": False}
    assert args.sections["training"]["output_dir"] == str(tmp_path / "run")
    assert args.sections["training"]["save_steps"] == 0
    # policy-neutral: the recipe does not decide whether to compile
    assert options.get("primus_diffusion_compile.enable") is None
    if args.sections["data"]["source"] == "synthetic_latents":
        cfg = SyntheticConfig.from_options()
        assert cfg.device_resident and not cfg.per_step
        want = next(v for k, v in TOKENS.items() if k in path.name)
        assert cfg.tokens_per_sample() == want
        assert options.integer(SECTION + ".batch_size", 1) == (
            32
            if cfg.image_layout
            else (8 if "12480tok" in path.name else (1 if "75600tok" in path.name else 2))
        )
    else:
        assert args.sections["data"]["source"] == "flux_precomputed"
    options.reset_for_tests()


# ------------------------------------------------------------------------------------------ device_resident
def test_device_resident_moves_the_batch_once_and_keeps_the_values():
    host = _source(seed=5, rank=1, size=2)
    dev = _source(
        seed=5, rank=1, size=2, device="meta", device_resident=True
    )  # "meta": a non-host device on CPU
    b0 = next(iter(host))
    r0, r1 = dev.batch_at(0), dev.batch_at(7)
    assert r0["latents"].device.type == "meta" and r0["conditioning"]["text_embeds"].device.type == "meta"
    assert r0["latents"] is r1["latents"]  # one device batch, no new copy per step
    assert (
        r0 is not r1
        and r0["latents"].shape == b0["latents"].shape
        and r0["latents"].dtype == b0["latents"].dtype
    )


def test_device_resident_values_equal_the_host_batch_and_stay_a_pure_function():
    cpu = torch.device("cpu")
    host = _source(seed=5, rank=1, size=2)
    dev = _source(seed=5, rank=1, size=2, device=cpu, device_resident=True)
    for step in (0, 3):
        assert _same(host.batch_at(step), dev.batch_at(step))
    other_rank = _source(seed=5, rank=0, size=2, device=cpu, device_resident=True)
    assert not _same(dev.batch_at(0), other_rank.batch_at(0))  # still depends on (seed, rank)
    # position and resume are untouched
    it = iter(dev)
    next(it), next(it)
    resumed = _source(seed=5, rank=1, size=2, device=cpu, device_resident=True)
    resumed.load_state_dict(dev.state_dict())
    assert resumed.step == 2


def test_device_resident_flux_layout_through_the_adapter():
    host = _source(FLUX, batch=1, adapter=_flux_adapter())
    dev = _source(FLUX, batch=1, adapter=_flux_adapter(), device=torch.device("cpu"), device_resident=True)
    a, b = host.batch_at(0), dev.batch_at(0)
    assert torch.equal(a["latents"], b["latents"]) and torch.equal(a["mean"], b["mean"])


def test_device_resident_is_a_no_op_without_a_gpu_and_default_is_off():
    assert SyntheticConfig(**SMALL).device_resident is False
    if not torch.cuda.is_available():
        src = _source(device_resident=True)
        assert src.device is None and next(iter(src))["latents"].device.type == "cpu"
