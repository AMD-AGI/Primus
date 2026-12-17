###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo router: sigmoid top-k with a selection bias and a routed scaling factor.

The selection math is Megatron's ``topk_routing_with_score_function`` (sigmoid scores,
``expert_bias`` for the choice only, sum-normalised, ``moe_router_topk_scaling_factor``).
This class only changes the gating GEMM and the weight dtype, as HF ``ErgoTopkRouter``:
the router weight is kept fp32 (``_keep_in_fp32_modules_strict``) and the logits are
``F.linear(x, W.to(x.dtype))`` accumulated in fp32.
"""

import torch

from primus.backends.megatron.core.transformer.ergo.norms import KeepFp32Mixin
from primus.backends.megatron.core.transformer.muse_spark.moe import (
    PrimusTopKRouter,
    _FSDP2LayoutBase,
    _primus_router_args_present,
    _RouterBase,
)

__all__ = ["ErgoTopKRouter"]


class ErgoTopKRouter(KeepFp32Mixin, _FSDP2LayoutBase, _RouterBase):
    """Sigmoid top-k router with fp32 weight and fp32-accumulated logits."""

    _ergo_fp32_params = ("weight",)

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if bool(getattr(config, "ergo_keep_fp32_params", True)):
            self.weight.data = self.weight.data.float()
        else:
            self._ergo_fp32_params = ()

    def routing(self, logits: torch.Tensor, **kwargs):
        # PrimusTopKRouter.routing under Primus's training args; upstream TopKRouter.routing when
        # the global args are Megatron-only or unset (converter, parity harness, unit tests).
        use_primus = self.__dict__.get("_use_primus_routing")
        if use_primus is None:
            use_primus = _primus_router_args_present()
            if use_primus is not None:
                self.__dict__["_use_primus_routing"] = use_primus
        if PrimusTopKRouter is not None and not use_primus:
            return super(PrimusTopKRouter, self).routing(logits, **kwargs)
        return super().routing(logits, **kwargs)

    def gating(self, input: torch.Tensor):
        weight = self.weight.to(device=input.device, dtype=input.dtype)
        return torch.nn.functional.linear(input.float(), weight.float())
