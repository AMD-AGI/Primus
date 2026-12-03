###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Backend plugin registry.

To support a new Primus backend, write a ``BackendPlugin`` subclass in this
package and add it to ``_PLUGINS``. Nothing else in the agent changes.
"""

from __future__ import annotations

from typing import Dict, List

from primus.agents.dataset_agent.backends.base import BackendPlugin
from primus.agents.dataset_agent.backends.megatron import MegatronPlugin
from primus.agents.dataset_agent.backends.megatron_bridge import MegatronBridgePlugin
from primus.agents.dataset_agent.backends.torchtitan import TorchTitanPlugin

_PLUGINS: Dict[str, BackendPlugin] = {
    p.name: p for p in (MegatronPlugin(), TorchTitanPlugin(), MegatronBridgePlugin())
}
ALIASES = {
    "megatron-lm": "megatron",
    "megatron-bridge": "megatron_bridge",
    "bridge": "megatron_bridge",
    "titan": "torchtitan",
}


def get_plugin(name: str) -> BackendPlugin:
    key = ALIASES.get(name.strip().lower(), name.strip().lower())
    if key not in _PLUGINS:
        raise KeyError(f"unknown backend '{name}'. Available: {sorted(_PLUGINS)}")
    return _PLUGINS[key]


def available_backends() -> List[str]:
    return sorted(_PLUGINS)
