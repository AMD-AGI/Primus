###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Create the communicators of Megatron's NCCL process groups on first use (``nccl_lazy_init``).

Megatron's ``initialize_model_parallel`` creates about twenty NCCL process groups, and a run
communicates on a few of them. PyTorch 2.14's NCCL backend creates a group's communicator at
the group's first collective. PyTorch 2.17's NCCL backend creates it when the group is created,
unless the group's ``pg_options.lazy_init`` is set. On gfx1250 one RCCL communicator holds
about 2.1 GiB of device memory (3.6 GiB in ``torch.cuda.mem_get_info``), so a run on
PyTorch 2.17 keeps tens of GiB for communicators it never uses.

This patch wraps ``megatron.core.parallel_state.create_group`` and sets ``lazy_init`` on the
options of every NCCL group created through it: the communicator is created at the group's
first collective, as on PyTorch 2.14. The default group of ``init_process_group``, groups
created elsewhere and groups of other backends (gloo, mpi) are left as they are.

``nccl_lazy_init``: ``null`` (default) is on for a single gfx1250 GPU only (world size 1),
``true`` on for every GPU and world size, ``false`` off. A PyTorch without
``ProcessGroupNCCL.Options.lazy_init`` is left alone.

Validated on one gfx1250 GPU only (world size 1), so the default stops there. With several
ranks each rank creates a group's communicator at its own first collective on that group;
that has not been run.
"""

import functools
import inspect

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_KEY = "megatron.parallel_state.nccl_lazy_init"
_TAG = f"[Patch:{_KEY}]"
_SPELLINGS = {
    **dict.fromkeys(("null", "none"), None),
    **dict.fromkeys(("true", "1", "on", "yes"), True),
    **dict.fromkeys(("false", "0", "off", "no"), False),
}


def lazy_init_option(value):
    """``nccl_lazy_init`` as None, True or False. A quoted YAML value or a CLI override can
    arrive as a string or an int (``"false"``, ``0``, ``"off"``, ``"null"``); anything that is
    not a spelling of the three is refused."""
    if value is None or isinstance(value, bool):
        return value
    try:
        return _SPELLINGS[str(value).strip().lower()]
    except KeyError:
        raise ValueError(f"nccl_lazy_init must be null, true or false, got {value!r}") from None


def lazy_pg_options(backend, pg_options, default_backend, options_cls):
    """``pg_options`` with ``lazy_init`` set, or None when the group is not to be changed.

    ``backend`` is the group's own (None = the default group's, ``default_backend``);
    ``options_cls`` builds the options of a group created without any.
    """
    if str(backend or default_backend).lower() != "nccl":
        return None
    if pg_options is None:
        pg_options = options_cls()
    if not hasattr(pg_options, "lazy_init"):
        return None
    pg_options.lazy_init = True
    return pg_options


def lazy_init_supported() -> bool:
    """Whether this PyTorch's NCCL process groups take ``lazy_init`` (2.17 and later)."""
    options_cls = getattr(getattr(torch.distributed, "ProcessGroupNCCL", None), "Options", None)
    try:
        return options_cls is not None and hasattr(options_cls(), "lazy_init")
    except Exception:  # noqa: BLE001 - a probe must never abort a run
        return False


def lazy_init_wanted(option) -> bool:
    """``nccl_lazy_init``: True = every GPU and world size, None = a single gfx1250 GPU only
    (world size 1), False = never. Asks for the default group's size and the current device's
    architecture, so call it once the rank has selected its device and created the default group."""
    if option is False or not lazy_init_supported():
        return False
    if option is True:
        return True
    from primus.core.utils.gpu_arch import is_gfx1250

    return torch.distributed.get_world_size() == 1 and is_gfx1250()


def wrap_create_group(create_group, option):
    """``create_group`` that sets ``lazy_init`` on the NCCL groups it creates."""
    option = lazy_init_option(option)
    signature = inspect.signature(create_group)
    state = {"on": None, "groups": 0}

    @functools.wraps(create_group)
    def lazy_create_group(*args, **kwargs):
        # Decided at the first group, not when the patch is applied: by now the rank has
        # selected its device and created the default group.
        if state["on"] is None:
            state["on"] = lazy_init_wanted(option)
            log_rank_0(
                f"{_TAG} {'on' if state['on'] else 'off'} (nccl_lazy_init: {option}; null is on for a "
                f"single gfx1250 GPU only; needs ProcessGroupNCCL.Options.lazy_init)"
            )
        if not state["on"]:
            return create_group(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        pg_options = lazy_pg_options(
            bound.arguments.get("backend"),
            bound.arguments.get("pg_options"),
            torch.distributed.get_backend(),
            torch.distributed.ProcessGroupNCCL.Options,
        )
        if pg_options is None:
            return create_group(*args, **kwargs)
        bound.arguments["pg_options"] = pg_options
        state["groups"] += 1
        return create_group(*bound.args, **bound.kwargs)

    lazy_create_group.lazy_state = state
    return lazy_create_group


def _enabled(ctx: PatchContext) -> bool:
    return lazy_init_option(getattr(get_args(ctx), "nccl_lazy_init", None)) is not False


@register_patch(
    _KEY,
    backend="megatron",
    phase="before_train",
    description="Create the communicators of Megatron's NCCL process groups on first use",
    condition=_enabled,
)
def patch_nccl_lazy_init(ctx: PatchContext) -> None:
    from megatron.core import parallel_state

    from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched

    if is_patched(parallel_state, _KEY):
        return
    option = getattr(get_args(ctx), "nccl_lazy_init", None)
    parallel_state.create_group = wrap_create_group(parallel_state.create_group, option)
    mark_patched(parallel_state, _KEY)
