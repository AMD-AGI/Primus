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
from typing import Optional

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
)

STRATEGIES = ("per_block",)
MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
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
        ).validate()

    def compile_kwargs(self) -> dict:
        return {
            "backend": self.backend,
            "fullgraph": self.fullgraph,
            "dynamic": self.dynamic,
            "mode": None if self.mode == "default" else self.mode,
        }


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
