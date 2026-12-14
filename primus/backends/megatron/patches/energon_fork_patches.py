###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Make the Energon dataloader survive a non-fork start method.

GPU-Direct RDMA registers GPU memory through dmabuf, and a process holding such
a registration cannot ``fork``: the workers inherit device mappings that do not
survive the fork and segfault immediately, inside ``os.fork`` itself. Energon
hardcodes ``fork`` in both of its dataloader classes, so enabling GDR crashed as
soon as the dataloader built its workers.

``dataloader_patch`` handles the start method itself, by overriding the context
Energon asks for. What is left is that ``fork`` shared the dataset by memory
while ``forkserver`` and ``spawn`` must pickle it, which Energon's dataset is
not able to do: it holds a process group, a debug file handle, two lambdas
defined in a class body and three closures built inside ``__init__``, none of
which pickle resolves by qualified name.

This patch installs picklable equivalents from
``primus.backends.megatron.data.energon_picklable``. Two are plain rebinds; the
closures are built in the middle of ``__init__`` where nothing can reach them
from outside, so those need the source-rewrite helper.

Enabled by the same ``dataloader_mp_context`` module param that drives
``dataloader_patch``, since a fork-free start method is the only reason to want
any of this. The rewrites only change Energon's own classes, so a run that does
not use Energon is unaffected. ``EnergonDatasetProvider`` pins the process
start method itself, so that is limited to runs that build Energon loaders.

Version pin: the rewrites are written against the source of
``megatron-energon==7.3.2``, the version ``requirements.txt`` pins. A tree whose
source does not contain every expected fragment is refused before anything is
changed. Because the patch runner only logs a failing patch,
``EnergonDatasetProvider`` checks again with :func:`require_picklable_energon`
before it builds a loader, so the refusal stops the run there rather than as a
pickling error or a segfault in a worker. Moving the pin therefore means
re-checking these anchors; ``test_energon_fork_patches.py`` applies the patch to
the installed Energon and pickles a dataset under ``forkserver``, so a bump that
breaks it fails in CI rather than in a run.
"""

import importlib.util
import inspect
import sys

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

from ._source_patch_utils import patch_method_source_multi

ENERGON_PINNED_VERSION = "7.3.2"

_PARAM_NAME = "dataloader_mp_context"
_PATCHED_ATTR = "_primus_energon_no_fork_patched"
_LOG = "[Patch:megatron.energon_no_fork]"


def _mp_context(ctx: PatchContext):
    """Return the configured start method, or None."""
    try:
        args = get_args(ctx)
    except AssertionError:
        return None
    return getattr(args, _PARAM_NAME, None)


def _enabled(ctx: PatchContext) -> bool:
    """Only for a run that is actually leaving fork behind and has Energon installed."""
    mp_context = _mp_context(ctx)
    if mp_context is None or mp_context == "fork":
        return False
    return importlib.util.find_spec("megatron.energon") is not None


def _installed_energon_version() -> str:
    try:
        from importlib.metadata import version

        return version("megatron-energon")
    except Exception:
        return "unknown"


def _check_anchors(label: str, cls, replacements) -> None:
    """Refuse unless ``cls.__init__``'s source contains every anchor.

    Raises:
        RuntimeError: If the installed source does not contain every expected
            fragment, i.e. Energon is not the pinned version.
    """
    try:
        source = inspect.getsource(cls.__init__)
    except (OSError, TypeError) as exc:
        raise RuntimeError(f"{_LOG} cannot read the source of {label}.__init__: {exc}") from exc
    missing = sum(1 for anchor, _ in replacements if anchor not in source)
    if missing:
        raise RuntimeError(
            f"{_LOG} {label}.__init__ is missing {missing} of {len(replacements)} expected "
            f"fragments. These rewrites are written against megatron-energon=="
            f"{ENERGON_PINNED_VERSION}; the installed version is {_installed_energon_version()}. "
            f"Refusing to guess, because getting this wrong segfaults the workers."
        )


def _rewrite(label: str, cls, replacements) -> None:
    """Rewrite ``cls.__init__`` (anchors already checked by :func:`_check_all`)."""
    patch_method_source_multi(cls, "__init__", replacements)
    log_rank_0(f"{_LOG} rewrote {label}.__init__ ({len(replacements)} fragments)")


_CRUDE_REPLACEMENTS = [
    (
        "            sample_loader=lambda sample: sample,\n",
        "            sample_loader=_identity_sample_loader,\n",
    )
]


def _check_crude_part_filter_default(init) -> dict:
    kwdefaults = init.__kwdefaults__
    if kwdefaults is None or "part_filter" not in kwdefaults:
        raise RuntimeError(
            f"{_LOG} CrudeWebdataset.__init__ has no keyword-only part_filter default; "
            f"installed Energon {_installed_energon_version()} differs from {ENERGON_PINNED_VERSION}."
        )
    return kwdefaults


def _patch_crude(picklable) -> None:
    """CrudeWebdataset: an identity sample loader and a default part filter."""
    from megatron.energon.flavors import crude

    crude._identity_sample_loader = picklable.identity_sample_loader
    _rewrite("CrudeWebdataset", crude.CrudeWebdataset, _CRUDE_REPLACEMENTS)

    # part_filter's default is a lambda in the signature, so it is a value rather
    # than code: swap the value instead of rewriting the source.
    init = crude.CrudeWebdataset.__init__
    kwdefaults = _check_crude_part_filter_default(init)
    init.__kwdefaults__ = {**kwdefaults, "part_filter": picklable.accept_all_parts}
    log_rank_0(f"{_LOG} replaced the CrudeWebdataset part_filter default")


# Both part_filter closures are the same line at different depths, so each
# anchor carries the line above it to stay unique.
_GENERIC_WEBDATASET_REPLACEMENTS = [
    (
        "                parts = set(part_filter)\n"
        "                part_filter = lambda part: part in parts\n",
        "                parts = set(part_filter)\n" "                part_filter = _PartInSet(parts)\n",
    ),
    (
        "            self._sample_loader = lambda sample: {\n"
        "                k: field_access(sample, v) for k, v in fields.items()\n"
        "            }\n",
        "            self._sample_loader = _FieldMapSampleLoader(fields)\n",
    ),
    (
        "            parts = set(access[0] for options in fields.values() for access in options)\n"
        "            part_filter = lambda part: part in parts\n",
        "            parts = set(access[0] for options in fields.values() for access in options)\n"
        "            part_filter = _PartInSet(parts)\n",
    ),
    (
        "        self._sample_loader = lambda sample: {\n"
        '            "__key__": sample["__key__"],\n'
        "            **inner_sample_loader(sample),\n"
        '            "__restore_key__": sample["__restore_key__"],\n'
        '            "__subflavors__": self.subflavors,\n'
        '            "__sources__": sample["__sources__"],\n'
        "        }\n",
        "        self._sample_loader = _KeyedSampleLoader(inner_sample_loader, self)\n",
    ),
]


def _patch_generic_webdataset(picklable) -> None:
    """DefaultGenericWebdatasetFactory: three closures built inside __init__."""
    from megatron.energon.flavors.webdataset import default_generic_webdataset as dgw

    dgw._PartInSet = picklable.PartInSet
    dgw._FieldMapSampleLoader = picklable.FieldMapSampleLoader
    dgw._KeyedSampleLoader = picklable.KeyedSampleLoader
    _rewrite(
        "DefaultGenericWebdatasetFactory",
        dgw.DefaultGenericWebdatasetFactory,
        _GENERIC_WEBDATASET_REPLACEMENTS,
    )


def _check_all() -> None:
    """Check every precondition before changing anything, so a refusal leaves Energon untouched.

    Raises:
        RuntimeError: On Python < 3.11 or an Energon whose source differs from the pin.
    """
    # worker_config_getstate builds on object.__getstate__, new in Python 3.11.
    if sys.version_info < (3, 11):
        raise RuntimeError(f"{_LOG} needs Python 3.11 or newer to pickle Energon's WorkerConfig.")
    from megatron.energon.flavors import crude
    from megatron.energon.flavors.webdataset import default_generic_webdataset as dgw

    _check_anchors("CrudeWebdataset", crude.CrudeWebdataset, _CRUDE_REPLACEMENTS)
    _check_crude_part_filter_default(crude.CrudeWebdataset.__init__)
    _check_anchors(
        "DefaultGenericWebdatasetFactory",
        dgw.DefaultGenericWebdatasetFactory,
        _GENERIC_WEBDATASET_REPLACEMENTS,
    )


def install_picklable_energon() -> bool:
    """Make Energon's datasets picklable. Idempotent; returns False if already done.

    The body of :func:`patch_energon_no_fork`, callable without a patch context
    so tests can apply it to the installed Energon.
    """
    from megatron.energon.worker import WorkerConfig

    from primus.backends.megatron.data import energon_picklable

    if getattr(WorkerConfig, _PATCHED_ATTR, False):
        return False
    _check_all()

    _patch_crude(energon_picklable)
    _patch_generic_webdataset(energon_picklable)

    # WorkerConfig holds a process group and a debug file handle, neither of
    # which pickles and neither of which a worker needs.
    WorkerConfig.__getstate__ = energon_picklable.worker_config_getstate
    log_rank_0(f"{_LOG} installed WorkerConfig.__getstate__")

    setattr(WorkerConfig, _PATCHED_ATTR, True)
    return True


def is_energon_picklable() -> bool:
    """Whether :func:`install_picklable_energon` has been applied in this process."""
    from megatron.energon.worker import WorkerConfig

    return bool(getattr(WorkerConfig, _PATCHED_ATTR, False))


def require_picklable_energon(mp_context) -> None:
    """Stop a non-fork Energon run whose datasets could not be made picklable.

    The patch runner logs a failing patch and carries on, so a refusal in
    ``megatron.energon_no_fork`` (wrong Energon version, Python < 3.11) would
    otherwise surface much later as an opaque pickling error at worker start.
    ``EnergonDatasetProvider`` calls this before building any loader: it applies
    the patch if it has not been applied and lets the refusal propagate.
    """
    if mp_context is None or mp_context == "fork" or is_energon_picklable():
        return
    try:
        install_picklable_energon()
    except Exception as exc:
        raise RuntimeError(
            f"dataloader_mp_context={mp_context!r} needs Energon's datasets to be picklable, "
            f"and {_LOG} could not make them so: {exc}. Use a megatron-energon=="
            f"{ENERGON_PINNED_VERSION} environment on Python 3.11+, or leave dataloader_mp_context "
            f"unset to keep fork."
        ) from exc


@register_patch(
    "megatron.energon_no_fork",
    backend="megatron",
    phase="before_train",
    priority=50,  # Must run before the dataloader is built.
    description=(
        "Make Energon's dataset picklable so its dataloader can run under "
        "forkserver/spawn, which GPU-Direct RDMA requires because a process "
        "holding a dmabuf registration cannot fork."
    ),
    condition=_enabled,
)
def patch_energon_no_fork(ctx: PatchContext) -> None:
    if not install_picklable_energon():
        log_rank_0(f"{_LOG} already applied; skipping")
        return
    log_rank_0(f"{_LOG} done; Energon dataset is picklable for '{_mp_context(ctx)}'")
