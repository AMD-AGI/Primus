###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""Trainer setup and the two Flux glue keys, ``fused_gated_residual`` and ``fused_bias_colsum``: a combination that cannot be
honoured is refused at setup whenever either key is on, not only when an MLP key is. Without the check no build hook applies
and the key is silently ignored.

The tests sit in their own module because importing the trainer imports the real Primus-Turbo; the collection order does not
matter (``test_flux_fused_ops::test_turbo_shape_predicate_is_used_only_when_exported_publicly`` looks only at the modules it
adds itself).
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import options  # noqa: E402

FLUX = "primus_diffusion_flux"
# what the trainer's setup reads here: no parallelism, no data, no training section keys
ARGS = SimpleNamespace(sections={"parallelism": {}, "data": {}, "training": {}})


def _setup(flux_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({FLUX: flux_options})
    DiffusersTrainer._validate_run_options(ARGS)


def test_the_colsum_key_alone_is_refused_at_setup(fresh_options):
    with pytest.raises(
        ValueError, match="fused_bias_colsum changes the backward of the MLP ops .*turn one on"
    ):
        _setup({"fused_bias_colsum": True})


def test_the_gated_residual_with_only_the_dual_key_is_refused_at_setup(fresh_options):
    with pytest.raises(
        ValueError, match="fused_gated_residual folds .*also turn on .*fused_mlp.*fused_single_mlp"
    ):
        _setup({"fused_gated_residual": True, "fused_adaln_dual": True})


def test_the_glue_keys_with_the_keys_they_need_pass_setup(fresh_options):
    keys = {"fused_adaln_dual": True, "fused_mlp": True, "fused_single_mlp": True}
    _setup({**keys, "fused_gated_residual": True, "fused_bias_colsum": True})
    _setup({"fused_mlp": True, "fused_bias_colsum": True})
    _setup({})  # neither glue key: nothing is checked
