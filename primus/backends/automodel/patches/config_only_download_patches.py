###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Pretraining downloads only the config files of a Hub model, not its weights.

A repair with no setting: the model built is the same, from fewer downloaded
files (see ``models/config_only_download.py``).
"""

from primus.core.patches import PatchContext, register_patch


@register_patch(
    "automodel.models.config_only_download",
    backend="automodel",
    phase="before_train",
    description="Random-init pretraining downloads only the config files of a Hub model",
    priority=50,
)
def apply(ctx: PatchContext) -> None:
    from primus.backends.automodel.models import config_only_download

    config_only_download.install()
