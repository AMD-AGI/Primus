###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The FLUX.2/Klein and Mochi model presets name registered diffusers-path models and set a checkpoint path."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import models, registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[6] / "primus" / "configs" / "models" / "diffusion"


@pytest.mark.parametrize(
    "preset,name,hub",
    [
        ("flux2_klein_diffusers.yaml", "flux2", "black-forest-labs/FLUX.2-klein-base-4B"),
        ("mochi_diffusers.yaml", "mochi", "genmo/mochi-1-preview"),
    ],
)
def test_preset_names_a_registered_model_and_a_path(preset, name, hub):
    models.load_all(strict=True)
    cfg = yaml.safe_load((ROOT / preset).read_text())["model"]
    assert cfg["impl"] == "diffusers" and cfg["name"] == name
    assert registry.get_by_name(cfg["name"]).name == name
    assert cfg["config"]["load_from_pretrained_path"] == "${PRETRAINED_PATH:" + hub + "}"


def test_load_all_discovers_both_models():
    loaded = models.load_all(strict=True)
    assert {"flux2", "mochi"} <= set(loaded)
    assert {"flux2", "mochi"} <= set(registry.registered_names())
