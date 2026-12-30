###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4 hyper-connections (HF ``Qwen4MoeTextGatedResidual``).

The residual is ``n = hc_count`` streams laid out wide, ``[..., n * C]``. Around each sublayer::

    normed = hc_norm(X)                       # per-stream zero-centred RMSNorm (group C)
    read   = sigmoid(up(silu(down(normed) / n)))
    x      = mean_s(read_s * normed_s)        # [..., C], the sublayer input (hc_norm is its norm)
    inject = 2 * sigmoid(block_inject(normed) / n)          # [..., n]
    X'     = X + inject_s * sublayer(x)

The model-level mixer is the read without the inject and replaces the final norm. Unlike
DeepSeek-V4's mHC there is no residual mixing matrix.

Everything is per token, so under sequence parallelism the module runs on the local ``s / tp``
shard; the parameters are replicated and carry ``sequence_parallel`` so their partial gradients
are summed over TP. Context parallelism needs nothing either.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from megatron.core.transformer.module import MegatronModule
from torch import Tensor

from primus.backends.megatron.core.transformer.qwen4_moe.kernels.hc_triton import (
    hc_combine_triton,
    hc_mix_inject_triton,
)

__all__ = ["Qwen4HyperConnection"]


class Qwen4HyperConnection(MegatronModule):
    """One read (+ inject) site; ``use_combine=False`` is the model-level mixer."""

    def __init__(self, config, use_combine: bool = True) -> None:
        super().__init__(config=config)
        self.n = int(config.hc_count)
        self.hidden_size = int(config.hidden_size)
        self.eps = float(config.layernorm_epsilon)
        self.use_combine = use_combine
        wide = self.n * self.hidden_size
        lowrank = int(config.hc_lowrank)
        dtype = config.params_dtype
        device = torch.cuda.current_device() if torch.cuda.is_available() else None

        self.hc_norm_weight = torch.nn.Parameter(torch.zeros(wide, dtype=dtype, device=device))
        self.input_mix_weight_down = torch.nn.Parameter(torch.empty(lowrank, wide, dtype=dtype, device=device))
        self.input_mix_weight_up = torch.nn.Parameter(torch.empty(wide, lowrank, dtype=dtype, device=device))
        params = [self.hc_norm_weight, self.input_mix_weight_down, self.input_mix_weight_up]
        if use_combine:
            self.block_inject_weight = torch.nn.Parameter(torch.empty(self.n, wide, dtype=dtype, device=device))
            params.append(self.block_inject_weight)
        else:
            self.block_inject_weight = None
        for p in params:
            p.sequence_parallel = bool(config.sequence_parallel)
        if config.perform_initialization:
            with torch.no_grad():
                for p in params[1:]:
                    torch.nn.init.xavier_uniform_(p)

    def forward(self, streams: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """``streams`` ``[..., n * C]`` -> ``(x [..., C], inject [..., n] or None)``."""
        return hc_mix_inject_triton(
            streams,
            self.hc_norm_weight,
            self.input_mix_weight_down,
            self.input_mix_weight_up,
            self.block_inject_weight,
            self.n,
            self.eps,
        )

    def combine(self, streams: Tensor, block_output: Tensor, inject: Tensor) -> Tensor:
        """``X + inject_s * block_output`` on the wide layout."""
        return hc_combine_triton(streams, block_output, inject, self.n)
