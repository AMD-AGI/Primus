###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The registered patches of ``combined_1f1b_head_prefix_layers`` / ``combined_1f1b_tail_defer_wgrad`` and of
``turbo_fused_grouped_gemm_delay_wgrad``, on CPU: what they install, that a later training with the options off
gets Megatron's schedule back, that a refused configuration stops the run, and the CUDA-graph scopes they accept.

The patch modules are loaded by path (importing the patches package imports every patch module).
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def edges():
    pytest.importorskip("primus.core.patches")
    return _load(
        "combined_1f1b_edges_patches_under_test",
        "primus/backends/megatron/patches/parallelism/combined_1f1b_edges_patches.py",
    )


@pytest.fixture
def deferred():
    pytest.importorskip("primus.core.patches")
    return _load(
        "deferred_expert_wgrad_patches_under_test",
        "primus/backends/megatron/patches/moe_patches/deferred_expert_wgrad_patches.py",
    )


GOOD = dict(
    num_layers=36,
    overlap_moe_expert_parallel_comm=True,
    pipeline_model_parallel_size=1,
    hidden_dropout=0.0,
    attention_dropout=0.0,
    turbo_fused_grouped_gemm=True,
    turbo_fused_grouped_gemm_delay_wgrad=True,
    fp8="hybrid",
    fp8_recipe="tensorwise",
)


def _fake_megatron(monkeypatch):
    def todays(*a, **kw):
        return "today"

    def edges_schedule(*a, head_layers, tail_layers, **kw):
        return ("edges", head_layers, tail_layers)

    schedules = SimpleNamespace(combined_1f1b_schedule_for_no_pipelining=todays)
    impl = SimpleNamespace(combined_1f1b_edges_schedule=edges_schedule)
    for name, module in (
        ("megatron", SimpleNamespace()),
        ("megatron.core", SimpleNamespace()),
        ("megatron.core.pipeline_parallel", SimpleNamespace(schedules=schedules)),
        ("megatron.core.pipeline_parallel.schedules", schedules),
        ("primus.backends.megatron.core.pipeline_parallel.combined_1f1b_edges", impl),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return schedules, todays


def test_edges_install_and_a_later_training_with_them_off(edges, monkeypatch):
    schedules, todays = _fake_megatron(monkeypatch)
    monkeypatch.setattr(edges, "get_args", lambda ctx: ctx)
    on = SimpleNamespace(**GOOD, combined_1f1b_head_prefix_layers=6, combined_1f1b_tail_defer_wgrad=24)
    assert edges._needs_patch(on)
    edges.patch_combined_1f1b_edges(on)
    assert schedules.combined_1f1b_schedule_for_no_pipelining() == ("edges", 6, 24)
    edges.patch_combined_1f1b_edges(on)  # a second training with them on: Megatron's schedule is kept once
    off = SimpleNamespace(**GOOD)
    assert edges._needs_patch(off)  # installed earlier: the patch runs to take it out
    edges.patch_combined_1f1b_edges(off)
    assert schedules.combined_1f1b_schedule_for_no_pipelining is todays
    assert not edges._needs_patch(off)


@pytest.mark.parametrize(
    "bad,word",
    [
        (dict(combined_1f1b_head_prefix_layers=36), "num_layers"),
        (dict(combined_1f1b_head_prefix_layers=4, pipeline_model_parallel_size=2), "PP1"),
        (dict(combined_1f1b_head_prefix_layers=4, overlap_moe_expert_parallel_comm=False), "overlap_moe"),
        (dict(combined_1f1b_head_prefix_layers=4, hidden_dropout=0.1), "dropout"),
        (dict(combined_1f1b_tail_defer_wgrad=True, turbo_fused_grouped_gemm_delay_wgrad=False), "deferred"),
        (dict(combined_1f1b_head_prefix_layers=4, fp8="e4m3", fp8_recipe="delayed"), "delayed FP8"),
        (dict(combined_1f1b_head_prefix_layers=4, moe_input_jitter_eps=0.01), "moe_input_jitter_eps"),
        (dict(combined_1f1b_head_prefix_layers=4, use_megatron_fsdp=True), "use_megatron_fsdp"),
    ],
)
def test_edges_validator_refusals_on_cpu(edges, bad, word):
    """The validator's refusals, each by its own message (test_combined_1f1b_edges.py skips without a GPU)."""
    with pytest.raises(ValueError, match=word):
        edges.validate_combined_1f1b_edges(SimpleNamespace(**{**GOOD, **bad}))
    assert edges.tail_layers(True) is None and edges.tail_layers(False) == 0 and edges.tail_layers(3) == 3


@pytest.mark.parametrize(
    "bad",
    [
        dict(combined_1f1b_head_prefix_layers=36),
        dict(
            combined_1f1b_head_prefix_layers=4,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=["attn"],
        ),
    ],
)
def test_edges_refusal_stops_the_run(edges, monkeypatch, bad):
    schedules, todays = _fake_megatron(monkeypatch)
    monkeypatch.setattr(edges, "get_args", lambda ctx: ctx)
    with pytest.raises(SystemExit):
        edges.patch_combined_1f1b_edges(SimpleNamespace(**{**GOOD, **bad}))
    assert schedules.combined_1f1b_schedule_for_no_pipelining is todays


@pytest.mark.parametrize(
    "precision", [dict(fp8=None), dict(fp8_recipe="mxfp8"), dict(fp8_recipe="blockwise")]
)
def test_deferred_wgrad_needs_fp8_tensorwise(deferred, precision):
    with pytest.raises(ValueError, match="fp8_recipe: tensorwise"):
        deferred.validate_turbo_fused_grouped_gemm_delay_wgrad(SimpleNamespace(**{**GOOD, **precision}))


def test_deferred_wgrad_refusal_stops_the_run(deferred, monkeypatch):
    monkeypatch.setattr(deferred, "get_args", lambda ctx: ctx)
    with pytest.raises(SystemExit, match="requires overlap_moe_expert_parallel_comm"):
        deferred.patch_turbo_fused_grouped_gemm_delay_wgrad(
            SimpleNamespace(**{**GOOD, "overlap_moe_expert_parallel_comm": False})
        )
    # an install that fails (a Megatron without the nodes it wraps) stops the run too
    monkeypatch.setattr(
        deferred, "_install", lambda: (_ for _ in ()).throw(ImportError("no TransformerLayerNode"))
    )
    with pytest.raises(SystemExit, match="no TransformerLayerNode"):
        deferred.patch_turbo_fused_grouped_gemm_delay_wgrad(SimpleNamespace(**GOOD))


@pytest.mark.parametrize(
    "graphs,ok",
    [
        (dict(), True),
        (dict(cuda_graph_impl="none"), True),
        (dict(cuda_graph_impl="local", cuda_graph_modules=["attn"]), True),
        (dict(cuda_graph_impl="local", cuda_graph_modules=["attn", "moe"]), False),
        (dict(cuda_graph_impl="local", cuda_graph_modules=[]), False),  # the whole layer
        (dict(cuda_graph_impl="transformer_engine", cuda_graph_modules=["attn"]), False),
    ],
)
def test_deferred_wgrad_accepts_attention_graphs_only(deferred, graphs, ok):
    args = SimpleNamespace(**GOOD, **graphs)
    if ok:
        deferred.validate_turbo_fused_grouped_gemm_delay_wgrad(args)
    else:
        with pytest.raises(ValueError, match="CUDA graphs"):
            deferred.validate_turbo_fused_grouped_gemm_delay_wgrad(args)


def test_graph_scope_takes_enum_members_and_legacy_switches():
    from enum import Enum

    from primus.core.utils.cuda_graph_scope import graphs_attention_only

    Module = Enum("CudaGraphModule", {"attn": 1, "moe": 3})  # Megatron's members have integer values
    assert graphs_attention_only(SimpleNamespace(cuda_graph_impl="local", cuda_graph_modules=[Module.attn]))
    assert graphs_attention_only(SimpleNamespace(cuda_graph_impl="local", cuda_graph_modules="attn"))
    assert not graphs_attention_only(
        SimpleNamespace(cuda_graph_impl="local", cuda_graph_modules=[Module.attn, Module.moe])
    )
    assert not graphs_attention_only(SimpleNamespace(cuda_graph_impl="none", enable_cuda_graph=True))
    assert not graphs_attention_only(SimpleNamespace(external_cuda_graph=True))
