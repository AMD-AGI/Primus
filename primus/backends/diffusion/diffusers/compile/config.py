###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Options of the per-block compile (section ``primus_diffusion_compile``). Default: off (the ``performance`` perf
policy turns it on for CP = 1). A model with MoE layers
(``ep_plan()``) compiles with ``fullgraph: false`` and runs each MoE layer eagerly behind one deliberate graph break (``hook.run_eagerly``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_compile"
options.declare(
    SECTION,
    "enable",  # compile the wrap units (the transformer blocks); default false
    "strategy",  # only "per_block": each FSDP wrap unit compiled on its own (the native default)
    "backend",  # torch.compile backend, default inductor
    "mode",  # torch.compile mode ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"); unset = default
    "fullgraph",  # error on a graph break instead of falling back; default true (as native); a model with MoE layers compiles with false
    "dynamic",  # dynamic shapes; default false (as native)
    "options",  # mapping of Inductor config entries passed as torch.compile(options=...), e.g. {combo_kernels: true}; default none
)

STRATEGIES = ("per_block",)
MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
#: What a value of ``options`` may be: a scalar. Inductor's own check then compares the type with the config entry's.
_OPTION_VALUE_TYPES = (bool, int, float, str)


def parse_compile_options(raw: Any) -> Tuple[Tuple[str, Any], ...]:
    """The ``options`` mapping as ``(key, value)`` pairs in the order written: a mapping of non-empty ``str`` to
    ``bool`` / ``int`` / ``float`` / ``str``; unset or empty gives ``()``. Anything else raises."""
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{SECTION}.options must be a mapping of Inductor config names to scalar values, got {raw!r}"
        )
    pairs = []
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{SECTION}.options keys must be non-empty strings, got {key!r}")
        if not isinstance(value, _OPTION_VALUE_TYPES):
            raise ValueError(
                f"{SECTION}.options.{key} must be a bool, int, float or string, got {value!r} "
                f"({type(value).__name__}); a null, list or mapping value is refused"
            )
        pairs.append((key.strip(), value))
    return tuple(pairs)


#: the modes that capture CUDA graphs (inductor's ``triton.cudagraphs``)
CUDAGRAPH_MODES = ("reduce-overhead", "max-autotune")
#: the ``backend`` value that captures CUDA graphs (dynamo's cudagraph trees), the same hazard through another key
CUDAGRAPH_BACKEND = "cudagraphs"


@dataclass(frozen=True)
class CompileConfig:
    enable: bool = False
    strategy: str = "per_block"
    backend: str = "inductor"
    mode: Optional[str] = None
    fullgraph: bool = True
    dynamic: bool = False
    #: Inductor config entries for ``torch.compile(options=...)``, as ``(key, value)`` pairs; empty = the call is unchanged
    options: Tuple[Tuple[str, Any], ...] = ()

    def validate(self) -> "CompileConfig":
        if self.strategy not in STRATEGIES:
            raise ValueError(
                f"{SECTION}.strategy must be one of {STRATEGIES}, got {self.strategy!r} "
                "(the native stack strategies need model methods the diffusers path does not have)"
            )
        if self.mode is not None and self.mode not in MODES:
            raise ValueError(f"{SECTION}.mode must be one of {MODES}, got {self.mode!r}")
        if not self.backend:
            raise ValueError(f"{SECTION}.backend must not be empty")
        if self.options:
            # torch.compile takes either a mode or options, never both; "default" is no mode (compile_kwargs maps it to None)
            if self.mode not in (None, "default"):
                raise ValueError(
                    f"{SECTION}.options cannot be combined with {SECTION}.mode={self.mode!r}: torch.compile accepts a "
                    "mode or options, not both. Put the mode's Inductor settings into options, or drop one of the two"
                )
            if self.backend != "inductor":
                raise ValueError(
                    f"{SECTION}.options are Inductor config entries but {SECTION}.backend is {self.backend!r}; "
                    "use backend: inductor or drop options"
                )
        return self

    @classmethod
    def from_options(cls) -> "CompileConfig":
        return cls(
            enable=options.flag(f"{SECTION}.enable", False),
            strategy=options.string(f"{SECTION}.strategy", "per_block").lower(),
            backend=options.string(f"{SECTION}.backend", "inductor"),
            mode=options.string(f"{SECTION}.mode", "") or None,
            fullgraph=options.flag(f"{SECTION}.fullgraph", True),
            dynamic=options.flag(f"{SECTION}.dynamic", False),
            options=parse_compile_options(options.get(f"{SECTION}.options")),
        ).validate()

    def compile_kwargs(self) -> dict:
        kwargs = {
            "backend": self.backend,
            "fullgraph": self.fullgraph,
            "dynamic": self.dynamic,
            "mode": None if self.mode == "default" else self.mode,
        }
        if self.options:  # absent when empty: the call is then exactly what it was before the key existed
            kwargs["options"] = dict(self.options)
        return kwargs


def moe_fullgraph_error() -> str:
    """The refusal of an explicit ``fullgraph: true`` for a model with MoE layers."""
    return (
        f"{SECTION}.fullgraph: true is refused for a model with MoE layers: the MoE layer runs eagerly (its dispatch reads the "
        "expert token counts on the host), so each MoE block has one deliberate graph break; leave fullgraph unset or set it to false"
    )


def check_moe_fullgraph(has_moe_layers: bool) -> None:
    """An explicit ``fullgraph: true`` with compile on is refused for a model that has MoE layers: the layers the compile hook runs eagerly,
    i.e. a non-empty ``ep_plan()`` of the built model (the class capability ``Capabilities.ep`` only says that the model *can* have them).
    """
    if (
        has_moe_layers
        and options.flag(f"{SECTION}.enable", False)
        and options.explicit(f"{SECTION}.fullgraph")
    ):
        if options.flag(f"{SECTION}.fullgraph", True):
            raise ValueError(moe_fullgraph_error())


def check_context_parallel(cp: int) -> None:
    """``torch.compile`` of the wrap units is not validated with context parallelism: refuse it rather than run an
    unverified (possibly recompiling or eager-falling-back) configuration. Lift this once the cause is understood.
    """
    if int(cp) > 1:
        raise ValueError(
            f"{SECTION}.enable is not supported with context parallelism (parallelism.sp_size {cp} > 1): torch.compile "
            "with Ulysses / ring attention is not validated yet. Run without compile, or with sp_size: 1"
        )
