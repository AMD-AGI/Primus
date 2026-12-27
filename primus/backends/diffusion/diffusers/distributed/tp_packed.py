###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Row-parallel linear over a packed input (Flux single-block ``proj_out``), and the diffusers ``_tp_plan`` read as data.

``proj_out`` of a Flux single block takes ``cat([attention output (dim), MLP hidden (4 * dim)])``. Under head
sharding each rank holds ``[attention slice | MLP slice]``, i.e. one slice of *each* block, which is not a contiguous
column range of the weight, so a plain ``Shard(1)`` DTensor would store a permuted layout (wrong full tensors for DCP
resharding and export). ``TpPackedRowLinear`` therefore keeps the weight whole and unsharded (checkpoint and export are
the stock layout at every tp), reads this rank's columns of every block in the forward and all-reduces the output
(forward all-reduce, identity backward; a functional collective, so the block compiles under ``fullgraph``). The weight
gradient is nonzero only on the local columns: a **partial** gradient that ``sync_tp_replicated_grads`` sums over ``tp``
(``_tp_partial_grad_params``). The bias is added after the reduce.
"""

import fnmatch
from typing import Any, Sequence

import torch
import torch.distributed._functional_collectives as funcol
from torch import nn


class _ReduceFromTp(torch.autograd.Function):
    """All-reduce (sum) in the forward, identity in the backward (the gradient of a replicated sum is replicated).

    The forward is a functional collective (``all_reduce`` + ``wait_tensor``: out of place, no in-place ``dist.all_reduce``
    on a clone), so ``torch.compile(fullgraph=True)`` traces it as a collective op of the graph under TP. The functional
    ``all_reduce`` has its own backward (another all-reduce), which is what the QK norm needs and what this packed row
    output must not have: the backward here is the identity and ``autograd.Function`` runs the forward without autograd.
    """

    @staticmethod
    def forward(ctx, x, group):
        return funcol.wait_tensor(funcol.all_reduce(x, "sum", group))

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class TpPackedRowLinear(nn.Linear):
    """``nn.Linear`` whose input is this rank's slice of each of ``_tp_blocks`` (sizes of the full input columns)."""

    _tp_group: Any = None
    _tp_rank = 0
    _tp_size = 1
    _tp_blocks: Sequence[int] = ()
    #: parameters whose gradient is a partial sum over tp (summed, not averaged, by ``sync_tp_replicated_grads``)
    _tp_partial_grad_params = ("weight",)

    def _local_weight(self) -> torch.Tensor:
        cols, off = [], 0
        for size in self._tp_blocks:
            chunk = size // self._tp_size
            cols.append(self.weight[:, off + self._tp_rank * chunk : off + (self._tp_rank + 1) * chunk])
            off += size
        return torch.cat(cols, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _ReduceFromTp.apply(nn.functional.linear(x, self._local_weight()), self._tp_group)
        return y if self.bias is None else y + self.bias


def check_packed(name: str, module: nn.Module, blocks: Sequence[int], tp: int) -> list:
    errors = []
    if type(module) is not nn.Linear:
        errors.append(f"{name}: is a {type(module).__name__}, not a plain nn.Linear")
        return errors
    if sum(blocks) != module.in_features:
        errors.append(f"{name}: packed blocks {list(blocks)} do not sum to in_features {module.in_features}")
    for size in blocks:
        if size % tp:
            errors.append(f"{name}: packed block {size} is not divisible by tp_size {tp}")
    return errors


def install_tp_packed_row(module: nn.Linear, tp_mesh, blocks: Sequence[int]) -> TpPackedRowLinear:
    """Swap ``module`` (a plain ``nn.Linear``) to the packed row-parallel linear over the 1-D ``tp_mesh``."""
    errors = check_packed("<module>", module, blocks, tp_mesh.size())
    if errors:
        raise ValueError("; ".join(errors))
    module.__class__ = TpPackedRowLinear
    module._tp_group = tp_mesh.get_group()
    module._tp_rank = tp_mesh.get_local_rank()
    module._tp_size = tp_mesh.size()
    module._tp_blocks = tuple(blocks)
    return module


def read_diffusers_tp_plan(model: nn.Module) -> tuple:
    """The class attribute ``_tp_plan`` of a diffusers model read as DATA (diffusers 0.43.0; ``apply_tensor_parallel`` is
    never called: it is private, refuses CPU and knows nothing about training). Returns ``(plan, packed)``: ``plan`` is
    ``{module name: ColwiseParallel() | RowwiseParallel()}`` and ``packed`` is ``{module name: block sizes}`` for the
    ``PackedRowwiseParallel`` entries (blocks from the Linear's ``_tp_packed_row_blocks``). Every glob must match a module
    and every style must be known: a diffusers release that changes its plan raises here instead of silently sharding
    something else."""
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    raw = getattr(model, "_tp_plan", None)
    if not raw:
        raise ValueError(f"{type(model).__name__} has no diffusers _tp_plan")
    names = [n for n, _ in model.named_modules()]
    plan, packed = {}, {}
    for pattern, style in raw.items():
        matched = [n for n in names if fnmatch.fnmatchcase(n, pattern)]
        if not matched:
            raise ValueError(f"{type(model).__name__}._tp_plan entry {pattern!r} matches no module")
        for name in matched:
            if style == "colwise":
                plan[name] = ColwiseParallel()
            elif style == "rowwise":
                plan[name] = RowwiseParallel()
            elif type(style).__name__ == "PackedRowwiseParallel":
                blocks = getattr(style, "blocks", None) or getattr(
                    model.get_submodule(name), "_tp_packed_row_blocks", None
                )
                if not blocks:
                    raise ValueError(f"{name}: PackedRowwiseParallel without blocks")
                packed[name] = tuple(blocks)
            else:
                raise ValueError(
                    f"{type(model).__name__}._tp_plan entry {pattern!r}: unsupported style {style!r}"
                )
    return plan, packed
