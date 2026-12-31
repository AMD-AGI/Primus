###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tokens a training forward really computes, for the log's throughput.

Megatron's log line counts ``seq_length`` tokens per sample. A data path whose micro-batches are
shorter than ``seq_length`` (variable-length SFT batches) reports what it ran with :func:`add`;
the log extension reads the totals of the iterations a line covers with :func:`take` and prints
the rate of the samples' own (unpadded) tokens. Per process: the logging rank's replica.

A count is filed under Megatron's ``consumed_train_samples`` at its forward, and a line takes
what lies below its own ``consumed samples``. The time a line is written does not matter then:
``light_log_sync_events`` writes it one step later, after the next iteration's forward.
"""

import collections
from typing import Optional, Tuple

_MAX_ITERATIONS = 4096  # iterations kept while no log line takes them

# [consumed samples at the forward, computed, unpadded] per iteration, oldest first
_iterations = collections.deque(maxlen=_MAX_ITERATIONS)


def add(computed: int, unpadded: int, consumed: int = 0) -> None:
    """One training micro-batch: ``computed`` tokens went through the model (its padded
    ``batch x width``), ``unpadded`` of them are the samples' own. ``consumed`` is
    ``consumed_train_samples`` at the forward: the same for every micro-batch of an iteration,
    larger for the next one."""
    if _iterations and _iterations[-1][0] == consumed:
        _iterations[-1][1] += int(computed)
        _iterations[-1][2] += int(unpadded)
    else:
        _iterations.append([consumed, int(computed), int(unpadded)])


def take(consumed: Optional[int] = None) -> Optional[Tuple[int, int, int]]:
    """``(computed, unpadded, iterations)`` of the iterations counted below ``consumed`` consumed
    samples (None: of every one), or None when there is none. They are taken out."""
    computed = unpadded = iterations = 0
    while _iterations and (consumed is None or _iterations[0][0] < consumed):
        _, c, u = _iterations.popleft()
        computed, unpadded, iterations = computed + c, unpadded + u, iterations + 1
    return (computed, unpadded, iterations) if computed else None
