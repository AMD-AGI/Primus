###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Cap the CTAs of the NCCL process groups that carry only a few bytes per step (``nccl_low_traffic_groups``).

On gfx1250 RCCL raises a communicator's point-to-point channels to fill the GPU (``RCCL_SATURATE_P2P_NCHANNELS``:
256 channels on four ranks, 64 per peer), and every channel to every peer holds its connection buffers, so a 4-rank
communicator takes about 8.9 GiB of device memory and a 1-rank one about 3.6 GiB. A run needs that for the groups
that move its gradients and parameters, not for groups whose only traffic is a scalar or a few kilobytes per step
(e.g. the grad-norm all-reduce of the distributed optimizer instance group, the router expert-bias token counts of
the tensor + data parallel group, a group used only while a buffer is set up).

This patch wraps ``megatron.core.parallel_state.create_group`` and sets ``config.max_ctas`` (NCCL's ``maxCTAs``,
which caps the communicator's channels) on the options of the NCCL groups whose ``group_desc`` is listed: their
communicators take about 0.75 GiB each. How RCCL moves the data of the other groups is unchanged.

``nccl_low_traffic_groups``: the ``group_desc`` names to cap (null / empty: none).
``nccl_low_traffic_max_ctas``: the cap (default 2).
"""

import functools
import inspect

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_KEY = "megatron.parallel_state.nccl_low_traffic_groups"
_TAG = f"[Patch:{_KEY}]"


def capped_pg_options(backend, pg_options, default_backend, options_cls, max_ctas):
    """``pg_options`` with ``config.max_ctas`` set, or None when the group is not to be changed.

    ``backend`` is the group's own (None = the default group's, ``default_backend``); ``options_cls`` builds the
    options of a group created without any.
    """
    if str(backend or default_backend).lower() != "nccl":
        return None
    if pg_options is None:
        pg_options = options_cls()
    config = getattr(pg_options, "config", None)
    if config is None or not hasattr(config, "max_ctas"):
        return None
    config.max_ctas = max_ctas
    return pg_options


def wrap_create_group(create_group, group_descs, max_ctas):
    """``create_group`` that caps the CTAs of the NCCL groups whose ``group_desc`` is in ``group_descs``."""
    group_descs = frozenset(group_descs)
    signature = inspect.signature(create_group)
    state = {"groups": []}

    @functools.wraps(create_group)
    def capped_create_group(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        desc = bound.arguments.get("group_desc")
        if desc not in group_descs:
            return create_group(*args, **kwargs)
        pg_options = capped_pg_options(
            bound.arguments.get("backend"),
            bound.arguments.get("pg_options"),
            torch.distributed.get_backend(),
            torch.distributed.ProcessGroupNCCL.Options,
            max_ctas,
        )
        if pg_options is None:
            return create_group(*args, **kwargs)
        bound.arguments["pg_options"] = pg_options
        state["groups"].append(desc)
        return create_group(*bound.args, **bound.kwargs)

    capped_create_group.low_traffic_state = state
    return capped_create_group


def _groups(ctx: PatchContext):
    return list(getattr(get_args(ctx), "nccl_low_traffic_groups", None) or [])


@register_patch(
    _KEY,
    backend="megatron",
    phase="before_train",
    description="Cap the CTAs (channels) of the listed low-traffic NCCL process groups",
    condition=lambda ctx: bool(_groups(ctx)),
)
def patch_nccl_low_traffic_groups(ctx: PatchContext) -> None:
    from megatron.core import parallel_state

    from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched

    if is_patched(parallel_state, _KEY):
        return
    groups = _groups(ctx)
    max_ctas = int(getattr(get_args(ctx), "nccl_low_traffic_max_ctas", 2) or 2)
    if max_ctas < 1:
        raise ValueError(f"nccl_low_traffic_max_ctas must be a positive integer, got {max_ctas}")
    parallel_state.create_group = wrap_create_group(parallel_state.create_group, groups, max_ctas)
    mark_patched(parallel_state, _KEY)
    log_rank_0(f"{_TAG} max_ctas {max_ctas} for the NCCL groups {groups}")
