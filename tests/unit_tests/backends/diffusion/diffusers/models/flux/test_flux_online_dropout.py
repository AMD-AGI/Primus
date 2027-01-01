###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Prompt dropout of the ``flux_online`` source: the same rule as ``flux_precomputed`` (the empty-prompt encodings
replace a sample's T5 and CLIP encodings, draws from a generator seeded by ``(seed, dp_rank, epoch, step)``), on fake
encoders (CPU)."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.data.config import DataConfig  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import data as fd  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.online import (  # noqa: E402
    FluxOnlineSource,
)

L, D, CLIP, N = 6, 8, 4, 32  # T5 rows and width, CLIP width, samples


class _Reader:
    shapes = [(8, 8, 1)] * N

    def read(self, i):
        return {"pixels": torch.full((3, 1, 8, 8), float(i)), "prompt": f"caption {i}", "video_path": f"v{i}"}


class _Vae:
    def posterior(self, pixels):
        mean = pixels[:, :1, :4, :4] * 1.0  # [B, 1, 4, 4], the sample id in every value
        return mean, torch.zeros_like(mean)


class _Text:
    """Deterministic encodings that depend on the prompt only: row ``i`` of a batch is never the empty value."""

    def encode_flux(self, prompts):
        ids = torch.tensor([float(p.split()[-1]) for p in prompts])
        return ids.view(-1, 1, 1).expand(-1, L, D).clone(), ids.view(-1, 1).expand(-1, CLIP).clone()


T5_EMPTY, CLIP_EMPTY = torch.full((L, D), -7.0), torch.full((CLIP,), -3.0)


def cfg(**kw):
    kw.setdefault("batch_size", 8)
    kw.setdefault("prefetch", 0)
    kw.setdefault("shuffle", False)
    kw.setdefault("bucketing", "none")
    kw.setdefault("sync_shapes", False)
    kw.setdefault("read_retries", 0)
    kw.setdefault("read_threads", 1)
    return DataConfig(**kw)


def source(rank=0, size=2, p=0.25, seed=0, empty=(T5_EMPTY, CLIP_EMPTY), **kw):
    return FluxOnlineSource(
        _Reader(), _Vae(), _Text(), cfg(**kw), rank, size, dropout=p, empty_encodings=empty, dropout_seed=seed
    )


def take(src, n):
    it = iter(src)
    return [next(it) for _ in range(n)]


def ids_of(batch):
    return [int(v) for v in batch["mean"][:, 0, 0, 0]]


def dropped_flags(src, n):
    """Per sample of ``n`` batches: dropped or not; asserts that kept rows are untouched and dropped ones are empty."""
    out = []
    for b in take(src, n):
        t5, clip = b["conditioning"]["encoder_hidden_states"], b["conditioning"]["pooled_projections"]
        for j, i in enumerate(ids_of(b)):
            dropped = bool((t5[j] == -7).all())
            assert torch.equal(t5[j], T5_EMPTY if dropped else torch.full((L, D), float(i)))
            assert torch.equal(clip[j], CLIP_EMPTY if dropped else torch.full((CLIP,), float(i)))
            out.append(dropped)
    return out


def test_prompt_dropout_rate_determinism_and_isolation():
    def src(rank=0, seed=0, p=0.25):
        return source(rank, 2, p, seed, epochs=40)

    flags = []
    s = src()
    for _ in range(4):
        flags += dropped_flags(
            s, 2
        )  # 2 batches of 8 per rank and epoch, each with its own (epoch, step) stream
    assert len(flags) == 64
    s = src()
    for _ in range(20):
        flags += dropped_flags(s, 2)
    rate = sum(flags) / len(flags)
    assert abs(rate - 0.25) < 0.07  # 352 draws
    assert dropped_flags(src(), 2) == flags[:16]  # same (seed, rank, epoch, step): the same draws
    assert dropped_flags(src(rank=1), 2) != flags[:16] and dropped_flags(src(seed=1), 2) != flags[:16]
    assert dropped_flags(src(p=1e-9), 2) == [False] * 16
    assert flags[:16] != flags[16:32]  # a later epoch draws anew
    assert flags[0:8] != flags[8:16]  # and so does every step of one epoch


def test_prompt_dropout_draws_are_the_flux_precomputed_ones():
    """Both sources call ``dropout_mask``, so the same ``(seed, dp_rank, epoch, step)`` drops the same positions."""
    latent = fd.FluxPrecomputedSource.__new__(fd.FluxPrecomputedSource)
    latent.dropout_seed, latent.dp_rank, latent.dropout = 3, 1, 0.4
    rows = fd._Rows(range(8))
    rows.epoch, rows.step = 2, 5
    want = latent._dropout_mask(rows)
    assert torch.equal(want, fd.dropout_mask(3, 1, 2, 5, 8, 0.4))
    s = source(rank=1, size=2, p=0.4, seed=3, epochs=3)
    it = iter(s)
    for _ in range(2 * 2 + 1):  # two epochs of 2 batches, then the batch of (epoch 2, step 0)
        b = next(it)
    # the batch of (epoch 2, step 1): the mask the latent path draws for the same key drops the same rows
    b = next(it)
    mask = fd.dropout_mask(3, 1, 2, 1, 8, 0.4)
    assert [bool((row == -7).all()) for row in b["conditioning"]["encoder_hidden_states"]] == mask.tolist()


def test_prompt_dropout_resumes_exactly_and_leaves_global_rngs_alone():
    s = source(0, 2, 0.5, 3)
    first = take(s, 1)
    state = s.state_dict()
    py, tc = random.getstate(), torch.get_rng_state()
    rest = take(s, 1)
    assert random.getstate() == py and torch.equal(
        torch.get_rng_state(), tc
    )  # dropout used its own generator
    r = source(0, 2, 0.5, 3)
    r.load_state_dict(state)
    again = take(r, 1)[0]
    assert torch.equal(
        again["conditioning"]["encoder_hidden_states"], rest[0]["conditioning"]["encoder_hidden_states"]
    )
    assert len(first) == 1


def test_the_resume_fingerprint_follows_the_dropout_seed_and_rate_and_a_run_without_dropout_keeps_its_own():
    plain = FluxOnlineSource(_Reader(), _Vae(), _Text(), cfg(), 0, 2)
    assert (
        source(p=0.0, seed=5).fingerprint == plain.fingerprint
    )  # no dropout: the fingerprint of an older run
    base = source(p=0.25, seed=1).fingerprint
    assert base != plain.fingerprint
    assert source(p=0.25, seed=1).fingerprint == base
    assert source(p=0.25, seed=2).fingerprint != base and source(p=0.5, seed=1).fingerprint != base
    r = source(p=0.25, seed=2)
    with pytest.raises(ValueError, match="does not match"):  # a resume with another seed is refused
        r.load_state_dict(source(p=0.25, seed=1).state_dict())


def test_empty_encodings_of_another_shape_are_refused_at_the_first_batch():
    wrong = (torch.zeros(L + 1, D), CLIP_EMPTY)
    with pytest.raises(ValueError, match="regenerate the empty encodings"):
        next(iter(source(p=0.5, empty=wrong)))
    with pytest.raises(ValueError, match="needs the empty encodings"):
        source(p=0.5, empty=None)


def test_the_builder_reads_the_dropout_options_and_the_run_seed(clean_options, tmp_path, monkeypatch):
    from primus.backends.diffusion.diffusers.models.flux import online as flux_online

    monkeypatch.setattr(
        flux_online, "build_parts", lambda cfg, config, device, route: (_Reader(), _Vae(), _Text())
    )
    np.save(tmp_path / "t5_empty.npy", np.full((1, L, D), -7.0, dtype=np.float16))
    np.save(tmp_path / "clip_empty.npy", np.full((1, CLIP), -3.0, dtype=np.float16))

    def build(**data):
        clean_options.load({fd.SECTION: {"batch_size": 8, "prefetch": 0, **data}})
        return flux_online.build_flux_online(config={"device": "cpu", "training_seed": 11})

    with pytest.raises(ValueError, match="in \\[0, 1\\)"):
        build(prompt_dropout=1.0)
    with pytest.raises(ValueError, match="needs primus_diffusion_data.empty_encodings_path"):
        build(prompt_dropout=0.1)
    src = build(prompt_dropout=0.5, empty_encodings_path=str(tmp_path))
    assert (src.dropout, src.dropout_seed) == (0.5, 11) and src.empty[0].shape == (L, D)
    off = build()
    assert off.dropout == 0.0 and off.empty is None and type(off.plan).__name__ != "_TaggingPlan"
