###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Data sources for the trainer. The data package registers real ones (latent datasets, online encoding)."""

from __future__ import annotations

from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    Mapping,
    Optional,
    Protocol,
    runtime_checkable,
)


@runtime_checkable
class DataSource(Protocol):
    """Yields batches ``{"latents", "conditioning", ...}``; optionally resumable.

    Factories are called ``factory(model=..., config=...)`` where ``config`` carries ``dp_rank`` and ``dp_size``:
    each data-parallel rank must read its own slice (ranks of a context-parallel group get the same
    ``dp_rank`` and so the same samples). A source that ignores them feeds every rank the same data.

    A source with ``state_dict``/``load_state_dict`` is registered as a state provider by the loop, so
    resume continues from the same position (exact resume is checked by the data package).
    """

    def __iter__(self) -> Iterator[Mapping[str, Any]]: ...


_SOURCES: Dict[str, Callable[..., DataSource]] = {}
_PAIR_SOURCES: set = set()


def register_data_source(name: str, factory: Callable[..., DataSource], provides_pairs: bool = False) -> None:
    """``provides_pairs``: the source yields preference batches (``rejected_latents`` next to ``latents``), which
    the ``dpo`` objective needs; the trainer refuses ``dpo`` with any other source."""
    if name in _SOURCES and _SOURCES[name] is not factory:
        raise ValueError(f"data source {name!r} is already registered")
    _SOURCES[name] = factory
    (_PAIR_SOURCES.add if provides_pairs else _PAIR_SOURCES.discard)(name)


def provides_pairs(name: str) -> bool:
    return name in _PAIR_SOURCES


def build_data_source(name: str, **kwargs: Any) -> DataSource:
    factory = _SOURCES.get(name)
    if factory is None:
        raise ValueError(f"unknown data source {name!r}; registered: {sorted(_SOURCES)}")
    return factory(**kwargs)


def dp_slice(config: Mapping[str, Any]) -> "tuple[int, int]":
    """``(dp_rank, dp_size)`` from a data-source config; single-process runs get ``(0, 1)``."""
    return int(config.get("dp_rank", 0)), int(config.get("dp_size", 1))


class CallableSource:
    """Batches from ``make_batch(index)``; position is checkpointed. Used by tests and smoke runs."""

    def __init__(self, make_batch: Callable[[int], Mapping[str, Any]], length: Optional[int] = None):
        self.make_batch = make_batch
        self.length = length
        self.index = 0

    def __iter__(self):
        while self.length is None or self.index < self.length:
            batch = self.make_batch(self.index)
            self.index += 1
            yield batch

    def state_dict(self) -> Dict[str, Any]:
        return {"index": self.index}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.index = int(state["index"])
