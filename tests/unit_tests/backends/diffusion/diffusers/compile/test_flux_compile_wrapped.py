###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux compile under activation checkpointing and FSDP2: the single-block swap happens before the blocks are wrapped
(``compile_prepare`` hook, order 290), so the graph count stays at 2 per mode (6 for train / eval 2 / eval tail 1)
instead of 3 per mode (9). CPU, counting backend; FSDP2 on two gloo ranks."""

import ast
import socket
import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    model as flux_model,
)
from tests.unit_tests.backends.diffusion.diffusers.compile import (  # noqa: E402
    flux_wrapped_worker as w,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fsdp_counts(activation_checkpointing, skip_prepare=False):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(
            w.run,
            args=(2, _free_port(), activation_checkpointing, skip_prepare, d),
            nprocs=2,
            join=True,
        )
        return [ast.literal_eval(open(f"{d}/{r}.txt").read()) for r in (0, 1)]


def test_activation_checkpointing_keeps_two_graphs_per_mode():
    assert w.build_and_count(activation_checkpointing=True, fsdp=False) == [2, 4, 6]


@pytest.mark.parametrize("activation_checkpointing", [False, True], ids=["fsdp", "fsdp+ac"])
def test_fsdp2_keeps_two_graphs_per_mode(activation_checkpointing):
    assert _fsdp_counts(activation_checkpointing) == [[2, 4, 6]] * 2


def test_without_the_pre_wrap_hook_fsdp_raises_instead_of_skipping():
    """What the compile hook alone (order 500) sees under FSDP: the FSDP-built class, not a stock block. (With AC on,
    FSDP wraps the checkpoint wrapper and the block inside it is still stock, so the look-through can swap it late.)
    """
    for result in _fsdp_counts(False, skip_prepare=True):
        assert isinstance(result, str) and "compile_prepare" in result, result


def test_prepare_after_fully_shard_raises_and_keeps_the_fsdp_class():
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(w.run_prepare_after_fsdp, args=(2, _free_port(), d), nprocs=2, join=True)
        assert [open(f"{d}/{r}.txt").read() for r in (0, 1)] == ["raised"] * 2


def test_prepare_raises_on_a_block_that_is_not_stock_instead_of_skipping():
    model = w.PrimusFluxTransformer(**w.CFG)

    class _Other(torch.nn.Module):
        pass

    model.single_transformer_blocks[1] = _Other()
    with pytest.raises(RuntimeError, match=r"single_transformer_blocks\[1\].*_Other"):
        model.prepare_for_compile()


def test_prepare_swaps_through_a_checkpoint_wrapper_and_keeps_state_dict_keys():
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        apply_activation_checkpointing,
    )

    model = w.PrimusFluxTransformer(**w.CFG)
    apply_activation_checkpointing(model)
    keys = list(model.state_dict())
    model.prepare_for_compile()
    model.prepare_for_compile()  # idempotent on wrapped blocks
    inner = [b._checkpoint_wrapped_module for b in model.single_transformer_blocks]
    assert all(type(b) is flux_model._ContiguousOutputSingleBlock for b in inner)
    assert list(model.state_dict()) == keys


def test_hook_applies_only_when_compile_is_on(fresh_options):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.compile.hook import CompilePrepareBuildHook

    components.load_all()
    model = w.PrimusFluxTransformer(**w.CFG)
    h = CompilePrepareBuildHook()
    assert not h.applies(model, None)
    fresh_options.load({"primus_diffusion_compile": {"enable": True}})
    assert h.applies(model, None)
    assert h.apply(model, None) is model
