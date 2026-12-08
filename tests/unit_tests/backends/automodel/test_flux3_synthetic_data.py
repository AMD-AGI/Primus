###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the synthetic FLUX.3 Image Klein dataloader.

The set exists to produce an overfit signal, so it must be fixed per index while
varying across indices, and its batch must be what the ``flux3`` adapter reads.
Nothing here needs a GPU or any weights, and AutoModel is needed only for the
type ``build()`` returns: without it, that one call is replaced.
"""

import importlib.util
import types

import pytest

torch = pytest.importorskip("torch")

from primus.backends.automodel.models.flux3.data import synthetic  # noqa: E402

CHANNELS = 8
TEXT_DIM = 16


@pytest.fixture(autouse=True)
def automodel_build_type(monkeypatch):
    """The real build type when AutoModel is importable, else a stand-in with the
    same two fields, patched onto this module only."""
    try:
        found = importlib.util.find_spec("nemo_automodel.components.datasets.diffusion.loader")
    except (ModuleNotFoundError, ValueError):
        found = None
    if found is None:
        monkeypatch.setattr(synthetic, "_dataloader_build", types.SimpleNamespace)


def loader_config(**overrides):
    kwargs = dict(
        num_samples=4,
        in_channels=CHANNELS,
        grid_h=2,
        grid_w=3,
        text_seq_len=80,
        text_dim=TEXT_DIM,
        num_workers=0,
        pin_memory=False,
    )
    kwargs.update(overrides)
    return synthetic.SyntheticFlux3DataloaderConfig(**kwargs)


class TestSyntheticDataset:
    @staticmethod
    def make(**overrides):
        kwargs = dict(
            num_samples=8,
            in_channels=CHANNELS,
            grid_h=2,
            grid_w=3,
            text_seq_len=80,
            text_dim=TEXT_DIM,
            feature_scale=0.1,
            latent_scale=1.0,
            seed=7,
        )
        kwargs.update(overrides)
        return synthetic.SyntheticFlux3Dataset(**kwargs)

    def test_an_index_yields_the_same_sample_every_time(self):
        first, second = self.make(), self.make()
        for idx in range(8):
            assert torch.equal(first[idx]["image_latents"], second[idx]["image_latents"])
            assert torch.equal(first[idx]["text_embeddings"], second[idx]["text_embeddings"])

    def test_different_indices_get_different_conditioning(self):
        dataset = self.make()
        assert not torch.equal(dataset[0]["text_embeddings"], dataset[1]["text_embeddings"])
        assert not torch.equal(dataset[0]["image_latents"], dataset[1]["image_latents"])

    def test_the_dtypes_are_the_ones_the_processor_writes(self):
        sample = self.make()[0]
        assert sample["image_latents"].dtype == torch.float32
        assert sample["text_embeddings"].dtype == torch.float16

    @pytest.mark.parametrize("text_seq_len", [79, 100, 161])
    def test_a_text_width_off_the_80_token_grid_is_refused(self, text_seq_len):
        with pytest.raises(ValueError, match="multiple of 80"):
            self.make(text_seq_len=text_seq_len)

    @pytest.mark.parametrize(
        "field", ["num_samples", "in_channels", "grid_h", "grid_w", "text_seq_len", "text_dim"]
    )
    def test_a_non_positive_size_is_refused(self, field):
        with pytest.raises(ValueError, match=f"{field} must be at least 1"):
            self.make(**{field: 0})

    def test_share_text_features_hands_back_one_buffer(self):
        dataset = self.make(share_text_features=True)
        assert dataset[0]["text_embeddings"] is dataset[3]["text_embeddings"]
        assert not torch.equal(dataset[0]["image_latents"], dataset[3]["image_latents"])


class TestSyntheticLoader:
    def test_the_defaults_describe_1024_px_at_the_released_width(self):
        config = synthetic.SyntheticFlux3DataloaderConfig()
        assert (config.in_channels, config.grid_h, config.grid_w) == (128, 64, 64)
        assert (config.text_seq_len, config.text_dim) == (160, 20480)
        assert config.drop_last is True
        assert config.share_text_features is False

    def test_a_batch_meets_the_adapter_contract(self):
        built = loader_config().build(dp_rank=0, dp_world_size=1, batch_size=2)
        batch = next(iter(built.dataloader))
        assert set(batch) == {"image_latents", "text_embeddings", "data_type"}
        assert batch["image_latents"].shape == (2, CHANNELS, 2, 3)
        assert batch["text_embeddings"].shape == (2, 80, TEXT_DIM)
        assert batch["data_type"] == "image"
        assert built.sampler is None

    def test_ranks_get_disjoint_shards(self):
        shards = []
        for rank in range(2):
            built = loader_config(num_samples=8, shuffle=False).build(
                dp_rank=rank, dp_world_size=2, batch_size=2
            )
            assert built.sampler is not None
            shards.append(set(built.sampler))
        assert shards[0].isdisjoint(shards[1])
        assert shards[0] | shards[1] == set(range(8))

    @pytest.mark.parametrize("world_size", [1, 2])
    def test_a_restored_loader_continues_mid_epoch(self, world_size):
        """The recipe checkpoints the loader's position only for a StatefulDataLoader;
        a plain DataLoader would restart the epoch on resume."""

        def build():
            built = loader_config(num_samples=16).build(dp_rank=0, dp_world_size=world_size, batch_size=2)
            if built.sampler is not None:
                built.sampler.set_epoch(3)
            return built.dataloader

        torch.manual_seed(0)
        loader = build()
        it = iter(loader)
        for _ in range(2):
            next(it)
        state = loader.state_dict()
        expected = [b["image_latents"] for b in it]

        resumed = build()
        resumed.load_state_dict(state)
        got = [b["image_latents"] for b in resumed]
        assert len(got) == len(expected) > 0
        assert all(torch.equal(a, b) for a, b in zip(got, expected))

    def test_a_loader_with_no_batch_is_refused(self):
        with pytest.raises(ValueError, match="no batch"):
            loader_config(num_samples=4).build(dp_rank=0, dp_world_size=8, batch_size=2)

    def test_sharing_features_is_warned_about(self, caplog):
        with caplog.at_level("WARNING"):
            loader_config(share_text_features=True).build(dp_rank=0, dp_world_size=1, batch_size=2)
        assert [r for r in caplog.records if "not meaningful" in r.getMessage()]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
