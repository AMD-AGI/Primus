###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""activation_checkpointing_skip_last_blocks: option parsing, validation, and which blocks get the wrapper."""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402

SEC = "primus_diffusion_parallel"
KEY = "activation_checkpointing_skip_last_blocks"


class Toy(torch.nn.Module):
    def __init__(self, n=5):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(n))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x

    def activation_checkpoint_units(self):
        return list(self.blocks)


def wrapped(model):
    return [hasattr(b, "_checkpoint_wrapped_module") for b in model.blocks]


def test_option_is_declared_and_default_is_zero(fresh_options):
    options.load({SEC: {"activation_checkpointing": True, KEY: 3}})
    options.validate()
    assert fsdp.skip_last_blocks_from_options() == 3
    options.load({SEC: {"activation_checkpointing": True}})
    assert fsdp.skip_last_blocks_from_options() == 0


def test_negative_and_non_integer_are_refused(fresh_options):
    options.load({SEC: {KEY: -1}})
    with pytest.raises(ValueError, match=">= 0"):
        fsdp.skip_last_blocks_from_options()
    options.load({SEC: {KEY: "many"}})
    with pytest.raises(ValueError, match="integer"):
        fsdp.skip_last_blocks_from_options()


def test_misspelled_key_fails_validation(fresh_options):
    options.load({SEC: {"activation_checkpointing_skip_last_block": 2}})
    with pytest.raises(ValueError, match="skip_last_block"):
        options.validate()


def test_more_than_the_block_count_is_refused(fresh_options):
    options.load({SEC: {"activation_checkpointing": True, KEY: 6}})
    with pytest.raises(ValueError, match="exceeds"):
        fsdp.apply_activation_checkpointing(Toy(5))


def test_default_wraps_every_block(fresh_options):
    options.load({SEC: {"activation_checkpointing": True}})
    assert wrapped(fsdp.apply_activation_checkpointing(Toy(5))) == [True] * 5


@pytest.mark.parametrize("skip", [1, 3, 5])
def test_wrapper_is_applied_to_exactly_m_minus_n_blocks(fresh_options, skip):
    options.load({SEC: {"activation_checkpointing": True, KEY: skip}})
    model = fsdp.apply_activation_checkpointing(Toy(5))
    assert wrapped(model) == [True] * (5 - skip) + [False] * skip
    model(torch.randn(2, 4, requires_grad=True)).sum().backward()  # still trains


def test_works_with_keep_self_attention(fresh_options):
    options.load({SEC: {"activation_checkpointing": True, "keep_self_attention_outputs": True, KEY: 2}})
    model = fsdp.apply_activation_checkpointing(Toy(5))
    assert wrapped(model) == [True, True, True, False, False]


def test_logs_the_skipped_count(fresh_options, monkeypatch):
    lines = []
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    monkeypatch.setattr(selective_ac, "_log", lines.append)
    options.load({SEC: {"activation_checkpointing": True, KEY: 2}})
    fsdp.apply_activation_checkpointing(Toy(5))
    assert "AC: 2 of 5 blocks run without checkpointing" in lines
