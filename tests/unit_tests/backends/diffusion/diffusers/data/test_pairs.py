###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The preference-pair source: two latent datasets of the same prompts become one DPO batch stream."""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.data.pairs import PairMismatch  # noqa: E402
from primus.backends.diffusion.diffusers.trainer.data_source import (  # noqa: E402
    build_data_source,
    provides_pairs,
)
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    write_dataset,
)

SHAPES = [(64, 64, 5)] * 8


def _pairs(tmp_path, rejected_shapes=SHAPES, **cfg):
    components.load_all()
    chosen = write_dataset(tmp_path / "chosen", SHAPES)
    rejected = write_dataset(tmp_path / "rejected", rejected_shapes)
    return build_data_source(
        "preference_pairs",
        model=None,
        config={"path": chosen, "rejected_path": rejected, "dp_rank": 0, "dp_size": 1, **cfg},
    )


def test_registered_as_a_pair_source():
    components.load_all()
    assert provides_pairs("preference_pairs") and not provides_pairs("latents")


def test_batches_carry_rejected_latents_of_the_same_prompts(tmp_path, fresh_options):
    src = _pairs(tmp_path)
    it = iter(src)
    batches = [next(it) for _ in range(3)]
    for b in batches:
        assert b["latents"].shape == b["rejected_latents"].shape
        assert "latents" in b and "conditioning" in b and "prompts" in b
    # write_dataset fills sample i with the value i in both datasets: chosen == rejected here by construction
    assert torch.equal(batches[0]["latents"], batches[0]["rejected_latents"])


def test_rejected_conditioning_only_when_it_differs(tmp_path, fresh_options):
    src = _pairs(tmp_path)
    assert "rejected_conditioning" not in next(iter(src))  # same prompt, same embeddings


def test_missing_rejected_path_fails(tmp_path, fresh_options):
    components.load_all()
    chosen = write_dataset(tmp_path / "chosen", SHAPES)
    with pytest.raises(ValueError, match="needs data.rejected_path"):
        build_data_source("preference_pairs", model=None, config={"path": chosen})


def test_misaligned_prompts_stop_the_run(tmp_path, fresh_options):
    components.load_all()
    chosen = write_dataset(tmp_path / "chosen", SHAPES)
    other = write_dataset(tmp_path / "other", SHAPES)
    # the two datasets are read in different (seeded) orders: the same index gives different prompts
    from primus.backends.diffusion.diffusers.data.config import DataConfig
    from primus.backends.diffusion.diffusers.data.latents import LatentsSource
    from primus.backends.diffusion.diffusers.data.pairs import PreferencePairSource

    a = LatentsSource(chosen, DataConfig(batch_size=2, seed=1, shuffle=True, prefetch=0))
    b = LatentsSource(other, DataConfig(batch_size=2, seed=2, shuffle=True, prefetch=0))
    with pytest.raises(PairMismatch, match="prompts"):
        next(iter(PreferencePairSource(a, b)))


def test_shorter_rejected_dataset_stops_the_run(tmp_path, fresh_options):
    components.load_all()
    from primus.backends.diffusion.diffusers.data.config import DataConfig
    from primus.backends.diffusion.diffusers.data.latents import LatentsSource
    from primus.backends.diffusion.diffusers.data.pairs import PreferencePairSource

    cfg = DataConfig(batch_size=2, shuffle=False, prefetch=0, epochs=1)
    a = LatentsSource(write_dataset(tmp_path / "c", SHAPES), cfg)
    b = LatentsSource(write_dataset(tmp_path / "r", SHAPES[:4]), cfg)
    with pytest.raises(PairMismatch):
        list(PreferencePairSource(a, b))


def test_state_round_trip_resumes_exactly(tmp_path, fresh_options):
    src = _pairs(tmp_path)
    it = iter(src)
    next(it), next(it)
    state = src.state_dict()
    expected = next(it)
    fresh = _pairs(tmp_path)
    fresh.load_state_dict(state)
    got = next(iter(fresh))
    assert got["prompts"] == expected["prompts"]
    assert torch.equal(got["rejected_latents"], expected["rejected_latents"])


def test_skip_moves_both_sides(tmp_path, fresh_options):
    src = _pairs(tmp_path)
    assert src.skip(2) == 2
    ref = _pairs(tmp_path)
    it = iter(ref)
    next(it), next(it)
    assert next(iter(src))["prompts"] == next(it)["prompts"]


def test_shorter_rejected_dataset_fails_at_construction(tmp_path, fresh_options):
    components.load_all()
    chosen = write_dataset(tmp_path / "c", SHAPES)
    rejected = write_dataset(tmp_path / "r", SHAPES[:4])
    with pytest.raises(PairMismatch, match="8 samples and the rejected one 4"):
        build_data_source("preference_pairs", model=None, config={"path": chosen, "rejected_path": rejected})


def test_equal_count_but_different_shapes_fails_at_construction(tmp_path, fresh_options):
    components.load_all()
    chosen = write_dataset(tmp_path / "c", SHAPES)
    other = SHAPES[:3] + [(32, 32, 5)] + SHAPES[4:]
    rejected = write_dataset(tmp_path / "r", other)
    with pytest.raises(PairMismatch, match="sample 3 differ in shape"):
        build_data_source("preference_pairs", model=None, config={"path": chosen, "rejected_path": rejected})


def test_equal_shape_misaligned_data_is_caught_by_the_file_names(tmp_path, fresh_options):
    """Same count and shapes, but the rejected cache lists other files (a different prompt order): caught before step 1."""
    import json
    import os

    components.load_all()
    chosen = write_dataset(tmp_path / "c", SHAPES)
    rejected = write_dataset(tmp_path / "r", SHAPES)
    shard = os.path.join(rejected, "metadata_shard_0000.json")
    items = json.load(open(shard))
    items[0], items[1] = items[1], items[0]  # swap two samples' entries
    json.dump(items, open(shard, "w"))
    with pytest.raises(PairMismatch, match="different files"):
        build_data_source("preference_pairs", model=None, config={"path": chosen, "rejected_path": rejected})


def test_a_batch_without_prompts_fails_closed():
    from primus.backends.diffusion.diffusers.data.pairs import PreferencePairSource

    batch = {"latents": torch.zeros(1, 2), "conditioning": {}, "bucket": (1, 1, 1)}
    with pytest.raises(PairMismatch, match="no 'prompts'"):
        next(iter(PreferencePairSource([batch], [dict(batch)])))
