###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Deprecated location. The module now lives at ``primus.core.utils.git_metadata``.

It moved because it is backend-neutral and the AutoModel publisher needs it:
importing anything under ``primus.backends.megatron`` runs
``ensure_torch_jit_script``, so from here it could not be imported without
torch.

Kept as a re-export so an out-of-tree import of the old path keeps working.
Import from ``primus.core.utils.git_metadata`` instead; this will be removed.
"""

import warnings

from primus.core.utils.git_metadata import (  # noqa: F401
    collect_git_metadata,
    find_git_repository_root,
    format_env_variables,
    get_env_variables,
)

__all__ = [
    "collect_git_metadata",
    "find_git_repository_root",
    "format_env_variables",
    "get_env_variables",
]

warnings.warn(
    "primus.backends.megatron.training.git_metadata has moved to "
    "primus.core.utils.git_metadata; this alias will be removed.",
    DeprecationWarning,
    stacklevel=2,
)
