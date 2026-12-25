###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The configuration surface of the A6W4 -> FP8 forward switch that the README documents: the defaults of its keys and the
MLPerf mode refusing them. CPU only; nothing here needs Primus-Turbo.
"""

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.mlperf import logging as ml  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)

SECTION = "primus_diffusion_precision"
SWITCH_KEYS = ("fprop_switch_step", "fprop_after_switch", "fprop_switch_scaling")


# ---------------------------------------------------------------- the keys and their defaults
def test_the_documented_defaults_of_the_switch_keys():
    """README table: ``fprop_switch_step`` 0 (no switch), ``fprop_after_switch`` fp8, ``fprop_switch_scaling`` delayed,
    ``eval_precision`` same."""
    assert prec.Precision.fprop_switch_step == 0
    assert prec.Precision.fprop_after_switch == "fp8"
    assert prec.Precision.fprop_switch_scaling == "delayed"
    assert prec.Precision.eval_precision == "same"
    assert prec.FPROP_SWITCH_SCALINGS == ("delayed", "dynamic")


@pytest.mark.parametrize("key", SWITCH_KEYS)
def test_mlperf_mode_refuses_each_switch_key(fresh_options, key):
    """The MLPerf precision disclosure accounts for the keys it lists; the switch keys are not among them, so the MLPerf mode
    refuses a run that sets one (the README's "refused" table)."""
    assert key not in ml.UNDERSTOOD_KEYS[SECTION]
    with pytest.raises(
        ValueError, match=f"{SECTION}.{key}: the MLPerf precision disclosure does not account"
    ):
        ml.check_understood({SECTION: {key: "x"}})
    # the same check on the loaded options, as the MLPerf callback runs it
    value = {"fprop_switch_step": 7, "fprop_after_switch": "fp8", "fprop_switch_scaling": "delayed"}[key]
    options.load({SECTION: {"linear": "mxfp6", key: value}})
    with pytest.raises(ValueError, match=f"{SECTION}.*{key}"):
        ml.check_understood(options.loaded_sections())
