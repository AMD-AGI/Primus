###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the generation options and the validation-sampling callback (imported by ``components.load_all``)."""

from primus.backends.diffusion.diffusers.generate import (  # noqa: F401  (declares the options)
    config,
)
from primus.backends.diffusion.diffusers.generate.validation import ValidationSampler
from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_step_callback,
)

if not any(isinstance(c, ValidationSampler) for c in extension_points.step_callbacks):
    register_step_callback(
        ValidationSampler()
    )  # one no-op callback unless primus_diffusion_validation.every_n_steps
