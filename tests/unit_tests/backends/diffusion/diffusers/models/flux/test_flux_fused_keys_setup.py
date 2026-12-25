###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Setup-time refusals of the Flux fused keys (``DiffusersTrainer._validate_run_options``): they fail before any model
is built, from the options alone.

``tp_size`` / ``pp_size`` cannot come from a config on a base that has no tensor or pipeline parallelism (the argument
validator rejects them first), so the layouts are handed to ``_validate_run_options`` directly."""

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (  # noqa: E402
    _trainer_args,
)

FLUX = "primus_diffusion_flux"
KEYS = ("fused_qkv", "fused_gelu", "fused_adaln", "fused_adaln_dual")

LAYOUTS = [
    pytest.param({}, 4, "is not supported with LoRA", id="lora"),
    pytest.param({"sp_size": 2}, 0, "is not supported with context parallelism", id="sp_size"),
    pytest.param({"tp_size": 2}, 0, "is not supported with tensor parallelism", id="tp_size"),
    pytest.param({"pp_size": 2}, 0, "is not supported with pipeline parallelism", id="pp_size"),
]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("parallelism, lora_rank, message", LAYOUTS)
def test_setup_refuses_the_key_with_lora_and_the_unsupported_parallelism(
    fresh_options, key, parallelism, lora_rank, message
):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    sections = {FLUX: {key: True}}
    if lora_rank:
        sections["primus_diffusion_lora"] = {"rank": lora_rank}
    options.load(sections)
    with pytest.raises(ValueError, match=f"{key} {message}"):
        DiffusersTrainer._validate_run_options(_trainer_args(**parallelism))


def test_setup_refuses_adaln_without_gelu_before_a_model_is_built(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({FLUX: {"fused_adaln": True}})
    with pytest.raises(
        ValueError, match=f"{FLUX}.fused_adaln re-implements .* turn {FLUX}.fused_gelu on too"
    ):
        DiffusersTrainer._validate_run_options(_trainer_args())
    for sections in (
        {FLUX: {"fused_adaln": True, "fused_gelu": True}},
        {FLUX: {"fused_gelu": True}},
        {FLUX: {"fused_adaln_dual": True}},
        {},
    ):
        options.load(sections)
        DiffusersTrainer._validate_run_options(_trainer_args())  # the dependency holds: no refusal
