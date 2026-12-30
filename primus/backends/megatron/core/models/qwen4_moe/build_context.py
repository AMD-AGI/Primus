###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One cached spec provider per Qwen4 config (GLM-5.3 pattern).

Only the MoE layer is built from specs; attention, GDN, hyper-connections and PLE are
Qwen4-owned modules. The provider is Primus-Turbo's, which falls back to TE when
``enable_primus_turbo`` is off.
"""

from __future__ import annotations

_PROVIDER_ATTR = "_qwen4_moe_spec_provider_singleton"


def resolve_qwen4_moe_provider(config):
    cached = getattr(config, _PROVIDER_ATTR, None)
    if cached is not None:
        return cached
    from primus.backends.megatron.core.extensions.transformer_engine_spec_provider import (
        PrimusTurboSpecProvider,
    )

    provider = PrimusTurboSpecProvider()
    try:
        setattr(config, _PROVIDER_ATTR, provider)
    except (AttributeError, TypeError):
        pass
    return provider


__all__ = ["resolve_qwen4_moe_provider"]
