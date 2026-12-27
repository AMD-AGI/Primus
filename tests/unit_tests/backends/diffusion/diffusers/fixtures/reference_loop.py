###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A minimal reference training loop for component tests.

Deliberately naive (no engine, no parallelism): component tests use it to check that their
piece (attention, quantization, wrapping, data) leaves the loss trajectory unchanged, without
waiting for the trainer. Flow matching with a linear path:
``x_t = (1 - t) * x0 + t * noise``, target = ``noise - x0``, MSE loss.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import torch


def flow_matching_loss(model, x0, conditioning, generator: Optional[torch.Generator] = None):
    noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
    t = torch.rand(x0.shape[0], generator=generator, dtype=x0.dtype)
    t_b = t.view(-1, *([1] * (x0.dim() - 1)))
    xt = (1 - t_b) * x0 + t_b * noise
    pred = model.predict(xt, t, conditioning)
    return torch.nn.functional.mse_loss(pred.float(), (noise - x0).float())


def run_reference_loop(
    model,
    make_batch: Callable[[int], tuple],
    steps: int = 20,
    lr: float = 1e-2,
    seed: int = 0,
    fixed_noise: bool = True,
) -> List[float]:
    """Train ``steps`` steps with AdamW and return the per-step losses.

    ``make_batch(step)`` returns ``(x0, _unused_timestep, conditioning)``; the batches repeat so the
    loss falls on a fixed sample set. With ``fixed_noise`` the noise and timesteps are redrawn from the
    same seed every step, so the loss is a deterministic function of the weights (a clean signal for
    "does this component change training"); otherwise they are fresh each step.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    losses = []
    model.train()
    for step in range(steps):
        x0, _, cond = make_batch(step)
        if fixed_noise:
            gen.manual_seed(seed)
        loss = flow_matching_loss(model, x0, cond, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
