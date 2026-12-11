###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo token routing (and optionally expert GEMMs) for DeepSpeed AutoEP layers.

DeepSpeed AutoEP moves routed rows with an RCCL all-to-all of one row per
(token, expert) pair, gathers them with ``x[idx]`` (a sort-based ``index_put``
in the backward) and runs ``torch._grouped_mm``, which on ROCm is a loop of
per-expert GEMMs. Its own DeepEP path needs the CUDA-only DeepEP v2 package.

``enable_turbo_moe`` keeps every AutoEP layer's router, expert parameters and
process groups (so ZeRO partitioning, the optimizer and checkpoints are
unchanged) and replaces only the token path of its forward with the one the
Megatron backend uses on ROCm:

  router -> turbo DeepEPTokenDispatcher.token_dispatch (intranode DeepEP: one copy
  per (token, destination rank), fused permute) -> experts ->
  token_combine (DeepEP combine) -> AutoEP's own output tail

With ``grouped_gemm=True`` the experts run as Turbo grouped GEMMs (gate+up in
one GEMM) with ``swiglu_with_probs`` applying the routing weights; otherwise
the layer's DeepSpeed ``GroupedExperts`` runs and the weights scale its output.
"""

from __future__ import annotations

import types
from typing import Any, List

import torch


def _autoep_layers(module: torch.nn.Module) -> List[torch.nn.Module]:
    return [m for m in module.modules() if type(m).__name__ == "AutoEPMoELayer"]


def check_supported(layer: Any) -> None:
    """Refuse layer configurations this route does not reproduce exactly."""
    problems = []
    if getattr(layer, "ep_size", 1) <= 1:
        problems.append(f"ep_size={layer.ep_size} (needs expert parallelism > 1)")
    if getattr(layer, "score_apply", "post") != "post":
        problems.append(f"score_apply={layer.score_apply!r} (only 'post')")
    if getattr(layer, "folding_group_handles", None) is not None:
        problems.append("AutoEP+AutoTP folding")
    if getattr(layer, "comm_backend", "comm") != "comm":
        problems.append(f"expert_parallel.comm_backend={layer.comm_backend!r} (leave it 'comm')")
    if getattr(layer, "dw_staging", None) is not None:
        problems.append("deferred expert weight gradients (dw_staging)")
    experts = getattr(layer, "experts", None)
    if experts is None or not all(hasattr(experts, w) for w in ("w1", "w2", "w3")):
        problems.append(f"experts module {type(experts).__name__} has no w1/w2/w3")
    elif getattr(experts, "activation", "swiglu") != "swiglu":
        problems.append(f"expert activation {experts.activation!r} (only plain swiglu)")
    if problems:
        raise ValueError("[deepspeed] autoep_turbo_deepep cannot replace this AutoEP layer: " + "; ".join(problems))


def turbo_grouped_swiglu_mlp(
    experts: Any, x: torch.Tensor, tokens_per_expert: torch.Tensor, probs: torch.Tensor
) -> torch.Tensor:
    """SwiGLU expert MLP with Turbo grouped GEMMs; ``probs`` (one per row) scale the activation.

    DeepSpeed's weights are ``w1``/``w3`` ``[E, I, H]`` (gate/up) and ``w2`` ``[E, H, I]``,
    i.e. ``x @ w[e]^T`` per expert, which is Turbo's ``trans_b=True``.
    """
    import primus_turbo.pytorch as turbo

    from primus.backends.deepspeed.swiglu_probs import swiglu_with_probs

    dtype = x.dtype
    group_lens = tokens_per_expert.to(device=x.device, dtype=torch.int64)
    w13 = torch.cat([experts.w1.to(dtype), experts.w3.to(dtype)], dim=1)  # [E, 2I, H]: [gate | up]
    gate_up = turbo.ops.grouped_gemm(x, w13, group_lens, trans_b=True)
    # Primus kernel, not turbo.ops.swiglu_with_probs: Turbo's takes the row count as a
    # constexpr and recompiles for every distinct count, i.e. on every MoE call here.
    h = swiglu_with_probs(gate_up, probs.float())
    return turbo.ops.grouped_gemm(h, experts.w2.to(dtype), group_lens, trans_b=True)


def gmm_grouped_swiglu_mlp(
    experts: Any, x: torch.Tensor, tokens_per_expert: torch.Tensor, probs: torch.Tensor
) -> torch.Tensor:
    """Same math as :func:`turbo_grouped_swiglu_mlp`, using ``grouped_gemm.ops.gmm``.

    That is the per-expert hipBLASLt path of Megatron's legacy grouped GEMM. It needs host
    group sizes (one sync per call, as in Megatron) and handles experts with zero rows
    correctly. Turbo's HIPBLASLT grouped-GEMM backend gives wrong fwd/dgrad results there, and
    skewed routing produces such experts regularly.
    """
    from grouped_gemm.ops import gmm

    from primus.backends.deepspeed.swiglu_probs import swiglu_with_probs

    dtype = x.dtype
    w13 = torch.cat([experts.w1.to(dtype), experts.w3.to(dtype)], dim=1)  # [E, 2I, H]: [gate | up]
    w2 = experts.w2.to(dtype)  # [E, H, I]
    if x.shape[0] == 0:
        # gmm rejects all-zero group sizes. Keep the weights in the graph so they get (zero) grads.
        h = swiglu_with_probs(x @ w13[0].t(), probs.float())
        return h @ w2[0].t()
    batch_sizes = tokens_per_expert.to(device="cpu", dtype=torch.int64)
    gate_up = gmm(x, w13, batch_sizes, trans_b=True)
    h = swiglu_with_probs(gate_up, probs.float())
    return gmm(h, w2, batch_sizes, trans_b=True)


_EXPERT_MLP = {"turbo": turbo_grouped_swiglu_mlp, "gmm": gmm_grouped_swiglu_mlp}


def _turbo_forward(self, hidden_states: torch.Tensor):
    """Replacement for ``AutoEPMoELayer.forward`` (bound per instance)."""
    from deepspeed.module_inject.auto_ep_layer import RouterOutput

    bsz, seqlen, hdim = hidden_states.shape
    x = hidden_states.reshape(-1, hdim)
    ro = RouterOutput(*self.router(x, self.expert_bias))
    with torch.no_grad():
        self.tokens_per_expert.add_(ro.num_tokens_per_expert)

    # The dispatcher takes dense [T, E] probs plus the top-k indices and gathers
    # the selected ones back; the scatter keeps the router-score gradient.
    probs = torch.zeros(x.shape[0], self.num_experts, device=x.device, dtype=torch.float32)
    probs = probs.scatter(1, ro.selected_experts, ro.top_scores.float())

    disp = self._primus_turbo_dispatcher
    rows, tokens_per_expert, row_probs = disp.token_dispatch(x, probs, indices=ro.selected_experts)
    if self._primus_turbo_grouped_gemm:
        out = _EXPERT_MLP[self._primus_grouped_gemm_impl](self.experts, rows, tokens_per_expert, row_probs)
    else:
        counts = tokens_per_expert.to(device=rows.device, dtype=torch.int64)
        out = self.experts(rows, counts)
        out = (out.float() * row_probs.unsqueeze(-1)).to(rows.dtype)
    output = disp.token_combine(out).reshape(bsz, seqlen, hdim)
    return self._finalize_output(output, x, hidden_states, hdim)


def enable_turbo_moe(
    module: torch.nn.Module, num_cu: int = 80, grouped_gemm: bool = False, grouped_gemm_impl: str = "turbo"
) -> int:
    """Switch every AutoEP layer under ``module`` to the Turbo route; returns the layer count.

    ``grouped_gemm_impl`` picks the expert GEMMs when ``grouped_gemm`` is set: ``"turbo"``
    (Primus-Turbo grouped GEMM, device group sizes) or ``"gmm"`` (``grouped_gemm.ops.gmm``,
    host group sizes).
    """
    import primus_turbo.pytorch as turbo

    if grouped_gemm_impl not in _EXPERT_MLP:
        raise ValueError(f"grouped_gemm_impl must be one of {sorted(_EXPERT_MLP)}, got {grouped_gemm_impl!r}")
    layers = _autoep_layers(module)
    for layer in layers:
        check_supported(layer)
    for layer in layers:
        layer._primus_turbo_dispatcher = turbo.modules.DeepEPTokenDispatcher(
            num_experts=layer.num_experts,
            router_topk=layer.top_k,
            ep_group=layer.ep_group,
            deepep_use_comm_stream=False,
            deepep_num_use_cu=int(num_cu),
            # The Turbo grouped GEMM takes device counts, gmm host counts; DeepSpeed's experts take either.
            deepep_use_cuda_num_tokens_per_expert=bool(grouped_gemm) and grouped_gemm_impl == "turbo",
            deepep_async_finish=True,
            deepep_allocate_on_comm_stream=True,
        )
        layer._primus_turbo_grouped_gemm = bool(grouped_gemm)
        layer._primus_grouped_gemm_impl = grouped_gemm_impl
        # Eager like AutoEP's own forward: regional compile must not trace into the EP path.
        layer.forward = torch.compiler.disable(types.MethodType(_turbo_forward, layer))
    return len(layers)
