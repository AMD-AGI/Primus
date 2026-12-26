###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The CUDA-graph configurations that options running eager code around the layers accept."""

import enum


def _module_names(modules) -> list:
    """``cuda_graph_modules`` as names: Megatron's enum members (``CudaGraphModule.attn``, whose value is an
    integer) by their name, strings as given, a single string as a one-element list."""
    if modules is None:
        return []
    if isinstance(modules, (str, enum.Enum)):
        modules = [modules]
    return [m.name if isinstance(m, enum.Enum) else str(m) for m in modules]


def graphs_attention_only(args) -> bool:
    """No CUDA graphs, or local graphs of the attention module only (``cuda_graph_impl: local``,
    ``cuda_graph_modules: [attn]``): the expert, gradient-reduce and schedule code then runs eagerly.
    The legacy switches (``enable_cuda_graph``, ``external_cuda_graph``) count as graphs of the whole layer.
    """
    if getattr(args, "enable_cuda_graph", False) or getattr(args, "external_cuda_graph", False):
        return False
    impl = getattr(args, "cuda_graph_impl", "none")
    if impl in (None, "none"):
        return True
    modules = getattr(args, "cuda_graph_modules", None)
    if modules is None:  # the deprecated name
        modules = getattr(args, "cuda_graph_scope", None)
    return impl == "local" and _module_names(modules) == ["attn"]


def refuse_graphs_beyond_attention(args, option: str) -> None:
    if not graphs_attention_only(args):
        raise ValueError(
            f"{option}=True supports no CUDA graphs or cuda_graph_impl=local with cuda_graph_modules=[attn] only "
            f"(got cuda_graph_impl={getattr(args, 'cuda_graph_impl', None)!r}, "
            f"cuda_graph_modules={getattr(args, 'cuda_graph_modules', None)!r}, "
            f"enable_cuda_graph={getattr(args, 'enable_cuda_graph', False)!r}, "
            f"external_cuda_graph={getattr(args, 'external_cuda_graph', False)!r})."
        )
