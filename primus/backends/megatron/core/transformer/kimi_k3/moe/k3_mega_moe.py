###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kimi K3 Stable Latent MoE on Primus-Turbo's fused MegaMoE layer.

:class:`StableLatentMoE` on :class:`PrimusTurboMegaMoELayer` instead of
:class:`MoELayer`: the same router, latent projections, norm and shared
experts, with dispatch, the routed experts and combine in the fused op.
``build_stable_latent_moe_spec`` picks it when ``use_turbo_mega_moe`` is set.

The routed experts compute ``situ`` (``situ_activation.py``) in the op's
activation stage. The config still says ``activation_func = silu`` -- the
K3 specs put ``situ`` in the ``activation_func`` submodule slot instead
(``kimi_k3_layer_specs.py``) -- so the layer sets the experts' activation
itself rather than taking :func:`mega_moe_activation`'s SiLU default.
"""

from __future__ import annotations

from typing import Optional

import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    sharded_state_dict_default,
)

from primus.backends.megatron.core.extensions.mega_moe import (
    GLUActivation,
    PrimusTurboMegaMoELayer,
    mega_moe_precision,
)
from primus.backends.megatron.core.transformer.kimi_k3.moe.k3_stable_latent_moe import (
    StableLatentMoE,
    StableLatentMoESubmodules,
    build_routed_expert_norm,
    resolve_latent_size,
)
from primus.backends.megatron.core.transformer.kimi_k3.situ_activation import (
    situ_betas_from_config,
)
from primus.core.utils.module_utils import log_rank_0

__all__ = ["KimiK3MegaMoE"]


class KimiK3MegaMoE(PrimusTurboMegaMoELayer):
    """Kimi K3 MoE FFN on the fused MegaMoE op.

    Takes the arguments of :class:`StableLatentMoE`.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: Optional[StableLatentMoESubmodules] = None,
        layer_number: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        if not hasattr(GLUActivation, "situ"):
            raise RuntimeError(
                "use_turbo_mega_moe with Kimi K3 needs a Primus-Turbo whose MegaMoE computes situ "
                "(GLUActivation.situ)"
            )
        # the grouped experts compute situ only with this set (k3_mlp_activation_func); without it they
        # run silu, and MegaMoE would silently differ from them
        if not getattr(config, "use_te_activation_func", False):
            raise ValueError(
                "use_turbo_mega_moe with Kimi K3 needs use_te_activation_func: true (situ experts)"
            )
        if mega_moe_precision() != "bf16":
            raise ValueError(
                "use_turbo_mega_moe with Kimi K3 needs turbo_mega_moe_precision: bf16 (situ is bf16 only)"
            )
        latent = resolve_latent_size(config)
        super().__init__(
            config=StableLatentMoE._latent_config(config, latent),
            submodules=submodules,
            layer_number=layer_number,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
        )
        self.latent_size = latent
        self.routed_expert_norm = build_routed_expert_norm(self.config, submodules, latent)
        betas = situ_betas_from_config(config)
        self.experts.activation = GLUActivation.situ(*betas)
        log_rank_0(
            f"[MegaMoE] KimiK3MegaMoE: experts at width {latent}, situ beta {betas[0]} linear_beta {betas[1]}"
        )

    def postprocess(self, output: torch.Tensor) -> torch.Tensor:
        """Norm the combined routed output in latent space, then lift it back (``StableLatentMoE.postprocess``)."""
        if self.routed_expert_norm is not None:
            output = self.routed_expert_norm(output)
        return super().postprocess(output)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ):
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        sharded_sd = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if self.routed_expert_norm is not None:
            sharded_sd.update(
                sharded_state_dict_default(
                    self.routed_expert_norm, f"{prefix}routed_expert_norm.", sharded_offsets, metadata
                )
            )
        return sharded_sd
