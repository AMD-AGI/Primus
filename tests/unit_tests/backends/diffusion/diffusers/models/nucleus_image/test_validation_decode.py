###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image validation sampling: no ``decode`` family (CPU, meta-built tiny model)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.generate.validation import (  # noqa: E402
    SECTION,
    ValidationSampler,
)
from primus.backends.diffusion.diffusers.models.nucleus_image.model import (  # noqa: E402
    PrimusNucleusMoEImageTransformer,
)

TINY = dict(
    patch_size=2, in_channels=16, out_channels=4, num_layers=2, attention_head_dim=32, num_attention_heads=4,
    joint_attention_dim=48, axes_dims_rope=(8, 12, 12), moe_enabled=True,
    dense_moe_strategy="leave_first_block_dense", num_experts=4, moe_intermediate_dim=32, capacity_factors=2.0,
)  # fmt: skip


def _trainer(**section):
    """What ``ValidationSampler.on_train_begin`` reads of a trainer: the engine's mesh and base model."""
    model = PrimusNucleusMoEImageTransformer.load({"arch": dict(TINY), "seed": 0}, torch.float32, meta=True)
    components.load_all()
    options.load({SECTION: {"every_n_steps": 2, "pipeline_path": "/unused", **section}})
    options.validate()
    return SimpleNamespace(engine=SimpleNamespace(_pmesh=lambda: None, _base_model=lambda: model))


@pytest.mark.parametrize("decode", ["flux", "wan"])
def test_validation_decode_is_refused_at_the_start_for_nucleus_image(fresh_options, decode):
    """Nucleus-Image has no decode family: the run is refused at the start, not with a VAE shape error at the first
    validation sample."""
    with pytest.raises(
        ValueError, match=rf"decode: {decode} is not supported for PrimusNucleusMoEImageTransformer.*none"
    ):
        ValidationSampler().on_train_begin(_trainer(decode=decode))


def test_validation_without_decode_is_accepted_for_nucleus_image(fresh_options):
    ValidationSampler().on_train_begin(_trainer())  # latent files only
