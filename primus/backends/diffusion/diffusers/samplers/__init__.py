###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""ODE and SDE flow-matching samplers with per-step log-probabilities, trajectories and replay.

``FlowMatchSampler`` is the one implementation of ``protocols.Sampler``; ``config.SamplerConfig`` holds its
options (section ``primus_diffusion_sampler``). Nothing is imported here: the modules import torch.
"""
