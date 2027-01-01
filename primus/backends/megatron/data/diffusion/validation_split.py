# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Startup check of the Flux validation split.

``eval_timestep_source: dataset`` evaluates each validation sample at the timestep its sidecar
carries. A split ingested before the ingest carried the ``timestep`` column through has none, and
without this check the run trains up to its first evaluation and stops there. The check reads one
sidecar from the split at startup instead.

Kept apart from ``eval_budget``, the other evaluation checks: those are functions of the
arguments, and ``eval_budget`` is kept free of Energon imports, which this check needs to resolve
the split.
"""

import shlex
import tarfile
from typing import Any, Optional, Tuple

from megatron.energon.epathlib import EPath
from megatron.energon.errors import FatalSampleError
from megatron.energon.flavors import WebdatasetMeta

from primus.backends.megatron.training.eval_budget import EvalCoverageError
from primus.backends.megatron.training.eval_timesteps import DATASET_TIMESTEPS
from primus.core.utils.module_utils import log_rank_0

__all__ = ["assert_validation_split_carries_timesteps"]

_CONFIG = "primus/configs/data/megatron/diffusion/preprocessing/mlperf_flux1_val.yaml"
_README = "primus/configs/data/megatron/diffusion/README.md"


def _prepare_command(root: str) -> str:
    """The ``energon prepare`` call that re-indexes a dataset with a replaced ``val/``.

    The patterns are the ones ingest's finalize step indexes with, and ``--skip-dataset-yaml`` keeps the
    ``dataset.yaml`` it wrote. Without them ``energon prepare`` asks for a train/val/test ratio and offers to
    rewrite ``dataset.yaml`` without its subflavors.
    """
    return (
        f"energon prepare {shlex.quote(root)} --split-parts 'train:train/.*' --split-parts 'val:val/.*' "
        "--force-overwrite --skip-dataset-yaml"
    )


def _replacement_steps(root: str) -> str:
    """How to replace the validation split, as the val-only ingest config and the data README say.

    The val-only dataset that config builds has an empty train split, so it can only be the ``data_path``
    of an evaluation-only run; a training run needs its ``val/`` moved into the dataset it trains on.
    """
    return (
        f"Re-ingest the validation split into a fresh directory with {_CONFIG} (ingest skips shards that "
        "already exist, so pointing it at the existing directory keeps the old sidecars). For an "
        "evaluation-only run, point data_path at the new directory. Otherwise move the old val/ out of "
        f"{root} (energon prepare indexes every .tar under it, and the old shards repeat the new keys), move "
        f"the new val/ into {root}, and re-index with `{_prepare_command(root)}`. That is the split and the "
        "dataset.yaml that ingest writes; a plain energon prepare asks for a train/val/test ratio and offers "
        f"to rewrite dataset.yaml without its subflavors. See {_README}."
    )


def _if_mlperf(root: str, cause: str = "") -> str:
    """The condition under which the documented replacement applies, and the replacement."""
    return f"If this is the MLPerf validation split{cause}, replace it as follows. {_replacement_steps(root)}"


def _dataset_root(args: Any) -> Optional[str]:
    """The dataset directory the provider reads (the first entry of a ``data_path`` list)."""
    data_path = getattr(args, "data_path", None)
    if isinstance(data_path, (list, tuple)):
        data_path = data_path[0] if data_path else None
    return str(data_path) if data_path else None


def _first_sidecar(shard_path: EPath) -> Optional[Tuple[str, bytes]]:
    """The key and bytes of the first JSON sidecar in a shard, or None if it has none.

    Reads tar headers up to that member and the member itself: nothing after it, and no tensor data.
    """
    with shard_path.open("rb") as fileobj, tarfile.open(fileobj=fileobj, mode="r:") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".json"):
                return member.name.split(".", 1)[0], tar.extractfile(member).read()
    return None


def assert_validation_split_carries_timesteps(args: Any) -> None:
    """Refuse, before training starts, a validation split whose sidecars carry no ``timestep``.

    Applies under ``eval_timestep_source: dataset`` only, the source that raises at the first
    evaluation on a batch without a ``timestep`` (``mlperf_mode`` forces it); the caller decides
    whether evaluation is on. The split is resolved the way the loader resolves it
    (``WebdatasetMeta.from_config`` expands the brace patterns of ``split.yaml`` and honours
    ``exclude``), and the first sample of its first shard is read with the parser the cookers use,
    so a value the cookers refuse (a bool, a float, a null, out of range) is refused here with the
    cooker's own error.

    Only that one sample is read. A split that mixes shards ingested with and without the column,
    or carries a bad value further in, still stops at the first evaluation, where the collate
    checks every sample.

    A dataset that cannot be resolved here (no ``val`` split, a metadataset file, a missing path)
    is skipped with a log line and left to the loader construction that follows, which raises or
    turns evaluation off as before. A first shard that cannot be read, or whose first sidecar is not
    valid JSON, raises ``EvalCoverageError`` naming the dataset and the shard: the first evaluation
    would fail on it as well. The first shard that holds samples is the one read (the shard counts are
    already loaded, so this costs no read).
    """
    if getattr(args, "eval_timestep_source", None) != DATASET_TIMESTEPS:
        return

    root = _dataset_root(args)
    if root is None:
        log_rank_0("Validation split not checked at startup: no data_path")
        return
    try:
        meta = WebdatasetMeta.from_config(EPath(root), split_part="val")
    except Exception as exc:
        log_rank_0(
            f"Validation split not checked at startup: {root} does not resolve to a plain Energon "
            f"dataset with a val split ({type(exc).__name__}: {exc})"
        )
        return

    shard = next((candidate for candidate in meta.shards if candidate.count), meta.shards[0])
    try:
        first = _first_sidecar(shard.path)
    except Exception as exc:
        raise EvalCoverageError(
            f"The first shard of the validation split at {root} ({shard.name}) cannot be read "
            f"({type(exc).__name__}: {exc}), and the first evaluation would fail on it as well. "
            f"Restore the shard. {_if_mlperf(root)}"
        ) from exc
    if first is None:
        raise EvalCoverageError(
            f"The first shard of the validation split at {root} ({shard.name}) holds no JSON sidecar (the "
            f"shard may be truncated), so no sample in it carries the 'timestep' that "
            f"eval_timestep_source: {DATASET_TIMESTEPS} needs. Restore the shard. {_if_mlperf(root)}"
        )
    key, sidecar = first

    # Imported here so that importing the provider does not load the diffusion task encoders
    # (the video ones included) for the runs that never reach this point.
    from primus.backends.megatron.data.diffusion.task_encoders.image import (
        _sidecar_timestep,
    )

    try:
        timestep = _sidecar_timestep({"json": sidecar, "__key__": key})
    except FatalSampleError:
        raise  # names the sample and the bad value already
    except Exception as exc:
        raise EvalCoverageError(
            f"The first sidecar of the validation split at {root} ({shard.name}, sample {key!r}) cannot "
            f"be parsed ({type(exc).__name__}: {exc}), and the first evaluation would fail on it as "
            f"well. Restore the shard. {_if_mlperf(root)}"
        ) from exc
    if timestep is None:
        raise EvalCoverageError(
            f"eval_timestep_source is {DATASET_TIMESTEPS!r}, but the validation split at {root} carries "
            f"no 'timestep' in its sidecars (first shard {shard.name}, sample {key!r}), and the first "
            f"evaluation would stop the run on it. "
            f"{_if_mlperf(root, ', ingested before that column was carried through')} Outside mlperf_mode, "
            f"eval_timestep_source: equidistant injects t = index % 8 instead, which does not reproduce "
            f"the dataset's image-to-timestep pairing."
        )
    log_rank_0(f"Validation split carries timesteps (checked sample {key!r} of {shard.name})")
