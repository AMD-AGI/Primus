###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A minimal out-of-tree model package for the ``primus.diffusion.models`` entry-point group.

A real plugin ships this in its own distribution and lists it in ``pyproject.toml``::

    [project.entry-points."primus.diffusion.models"]
    example = "my_package:register"

The entry point names a module (imported) or a no-argument function (called, as here); either way
``@register_model`` must run. The model subclasses a stock diffusers class (a stand-in here, so the
fixture needs no diffusers) and declares its capabilities and interface version explicitly.
"""

from primus.backends.diffusion.diffusers.interface import (
    INTERFACE_VERSION,
    Capabilities,
    PrimusDiffusionModel,
)
from primus.backends.diffusion.diffusers.registry import register_model

EXAMPLE_NAME = "example-plugin-model"


class StockModel:  # stands in for the diffusers class the model extends
    pass


class ExamplePluginModel(PrimusDiffusionModel, StockModel):
    INTERFACE_VERSION = INTERFACE_VERSION  # the interface version this plugin was written for
    capabilities = Capabilities(cp=True, lora=True)

    def predict(self, latents, timestep, conditioning, guidance=None):
        return latents

    def fsdp_wrap_units(self):
        return []


def register():
    register_model(StockModel, name=EXAMPLE_NAME)(ExamplePluginModel)
