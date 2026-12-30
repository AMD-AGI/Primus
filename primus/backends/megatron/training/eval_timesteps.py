###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Where validation timesteps come from, and how many there are.

The constants are read by the data layer (which validates each stored timestep
index against the count), by the diffusion forward step (which turns an index
into a sigma), by the Flux trainer (which validates the configured source) and
by the generic evaluation guard in ``eval_budget`` (which requires the dataset
source under ``mlperf_mode``).

Deliberately free of imports, as ``eval_session`` is. Defined in the forward step
or in the Energon task encoder, the evaluation guard would have to import one of
them. The point is to keep the forward step, the Flux model utilities and Energon
out of the guard's imports; torch is already loaded by the ``__init__`` of
``primus.backends.megatron``.
"""

# MLPerf Flux validation evaluates each sample at a fixed timestep drawn from
# {0/8, ..., 7/8}; the forward step turns the stored integer into sigma = t / 8.
NUM_VALIDATION_TIMESTEPS = 8

# Where validation timesteps come from. See the block above the resolve call in
# flux_forward_step_func for why inferring this from a missing data field is not
# good enough.
DATASET_TIMESTEPS = "dataset"
EQUIDISTANT_TIMESTEPS = "equidistant"
EVAL_TIMESTEP_SOURCES = (DATASET_TIMESTEPS, EQUIDISTANT_TIMESTEPS)
