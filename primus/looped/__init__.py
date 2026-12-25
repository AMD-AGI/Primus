"""Shared configuration for looped model execution."""

from dataclasses import dataclass
from itertools import chain

__all__ = ["FixedLoop"]


@dataclass(frozen=True)
class FixedLoop:
    prelude_layers: int
    core_layers: int
    coda_layers: int
    num_core_visits: int

    def __post_init__(self):
        for field, minimum in (
            ("prelude_layers", 0),
            ("core_layers", 1),
            ("coda_layers", 0),
            ("num_core_visits", 1),
        ):
            value = getattr(self, field)
            if type(value) is not int or value < minimum:
                raise ValueError(f"loop.{field} must be an integer >= {minimum}")

    def layer_order(self, depth: int):
        """Yield physical layer indices in forward execution order."""
        core_end = self.prelude_layers + self.core_layers
        if core_end + self.coda_layers != depth:
            raise ValueError(f"loop layer counts must sum to the effective backbone depth ({depth})")
        return chain(
            range(self.prelude_layers),
            chain.from_iterable(range(self.prelude_layers, core_end) for _ in range(self.num_core_visits)),
            range(core_end, depth),
        )
