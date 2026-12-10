###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice mixture-of-experts for the diffusers path, in plain torch: a router, an aux load-balancing loss, the aux-loss-free
selection bias and an expert-parallel dispatch with variable token counts (``primus_diffusion_moe.router: token_choice``).

This is the generic piece a Hunyuan / HiDream-type model uses (every token picks its own top-k experts, so the number of tokens per
expert is data dependent); the expert-choice path of ``ep.py`` (Nucleus-Image) is unchanged and stays the default. A model joins by
building ``TokenChoiceMoE`` blocks and declaring ``Capabilities(ep=True, ep_routers=("token_choice",))``. No NeMo import: the router
numerics (softmax / sigmoid scores, selection on ``score + bias``, weights from the unbiased scores, optional top-k renormalisation,
``f_i * P_i`` aux loss, ``sign(mean - load)`` bias update) and the aux-loss injection follow the NVIDIA NeMo AutoModel MoE contract
(``nemo_automodel/components/moe/layers.py``, ``megatron/moe_utils.py``, Apache-2.0) and are re-implemented here.

**Router** (``TokenChoiceGate``): fp32 logits (``F.linear(x.float(), W.float())``), ``score_func`` softmax over experts or sigmoid, the
top-k experts of ``score + e_score_correction_bias`` (the bias only selects), weights gathered from the unbiased scores, optional
``norm_topk_prob`` (weights / their sum) and ``route_scale``. Returns ``(weights [T, k], indices [T, k], aux_loss)``. A shared expert
is a hook of the block (``TokenChoiceMoE(shared_expert=...)``: any module ``[T, H] -> [T, H]``, replicated), its output is added to the
routed one.

**Aux loss.** ``aux = sum_i f_i * P_i`` with ``f_i = load_i * E / (k * T)`` (fraction of the local tokens sent to expert ``i``, 1 when
balanced) and ``P_i`` the mean full-softmax (or sigmoid) score of expert ``i``, in fp32, over the rank's own tokens. The loss is not
returned to the caller to add: ``AuxLossAutoScaler`` injects ``coeff * aux`` into the backward of the routing weights, with the gradient
``scale`` of the main loss (the trainer's ``1 / gradient_accumulation_steps``: ``TokenChoiceCallback`` sets it each step), so it is
weighted exactly like a term ``coeff * aux`` of the per-micro-batch loss. ``aux_loss`` in the return value is detached (for logging).
``primus_diffusion_moe.aux_loss_coeff`` (default 0 = off).

**Aux-loss-free bias.** ``e_score_correction_bias`` is a non-trainable fp32 per-expert buffer (persistent: it is in the model
``state_dict`` and therefore in every checkpoint). ``primus_diffusion_moe.bias_update_factor > 0`` turns the update on: the gate counts
the tokens each expert got (accumulated over the micro-batches of a step), and **after the optimizer step** the trainer hook
(``TokenChoiceCallback.on_optimizer_step``) sums the counts over the data-parallel group and does ``bias += factor * sign(mean(load) -
load)``. The bias is never touched inside forward or backward, so the routing of a step does not depend on that step's own counts.
Under activation checkpointing the recompute counts the same tokens again; every expert's count is doubled, ``sign(mean - load)`` does
not change.

**EP dispatch with variable counts.** Experts are placed contiguously (rank ``r`` owns ``[r*E/ep, (r+1)*E/ep)``), the expert weights
are ``Shard(0)`` DTensors on the ``ep`` axis like in ``ep.py``. Per layer and rank: sort the ``T*k`` (token, expert) pairs by expert; a
small ``all_to_all_single`` of the per-expert counts tells every rank how many rows each source sends for each local expert; the
counts go to the host **once** (one ``.tolist()``) to become the ``input_split_sizes`` / ``output_split_sizes`` of ``all_to_all_single``
on the activations; the received rows are regrouped per local expert, the experts run, and the reverse all-to-all uses the swapped
splits (the backward of an all-to-all with splits is the all-to-all with swapped splits). **This host sync is not avoidable with
variable splits.** It is confined to the token-choice mode: the expert-choice path (``ep.py``) stays sync free.

**Expert compute.** ``EXPERT_COMPUTE`` is the backend seam: a function ``(x_expert_major, counts, w_up, w_down) -> out`` for rows grouped
by expert (``counts`` a host list). ``loop`` (default) does one ``torch.matmul`` pair per local expert on its contiguous slice; an empty
expert still runs (zero rows) so its weight gets a zero gradient and not ``None``. A grouped GEMM backend (Primus-Turbo) plugs in
here; no kernel lives in Primus.

``grouped_mm`` (``primus_diffusion_moe.expert_backend: grouped_mm``, token-choice only, any ``ep_size`` including 1) runs both expert
GEMMs as one Turbo ``primus_turbo.pytorch.ops.grouped_gemm`` call each over the expert-major rows (``group_lens`` = the host counts as an
int64 device tensor, ``group_offs`` = their exclusive prefix sum, ``b = [L, K, N]``, ``trans_b=False``). The Turbo import is lazy
(``turbo_grouped_gemm``) and the option is refused at setup when Turbo or the op is missing (``require_grouped_mm``); Turbo takes
bf16 / fp16 only, so an fp32 activation raises. Expert-choice routing keeps ``bmm`` (equal counts: grouped GEMM has nothing to add).

**EP x CP.** Under context parallelism a rank holds a sequence shard of its sample and routes just that shard (token-choice routing is
per token, so the routing equals the unsharded one); the dispatch runs over the EP group, which may mix samples and shards
(``distributed/mesh.py``). The aux loss is a whole-sequence statistic: the gate sums the expert loads and the score sums over its CP
group (``gate.cp_group``; loads with no gradient, scores with an identity backward) and uses ``T * cp`` tokens, so every shard injects the
gradient of the sample's aux loss into its own scores. The bias update sums the loads over every data-parallel and context-parallel
rank (``ParallelMesh.data_cp_group``), so all CP ranks keep the same bias.

**Gradients under EP.** Each rank routes its own samples with the replicated router; the experts' gradients arrive from every ep rank
through the backward all-to-all (summed), the replicated parameters (router, shared expert, attention, ...) are averaged over the
data-parallel group by FSDP2 like any dense parameter, and the expert unit divides by ``dp`` (``apply_expert_fsdp``), exactly as for
expert-choice. The aux loss gradient reaches the router through the same path, so no extra rule is needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

_LOG = logging.getLogger(__name__)

SCORE_FUNCS = ("softmax", "sigmoid")


# --------------------------------------------------------------------------------------------- aux loss injection


class AuxLossAutoScaler(torch.autograd.Function):
    """Identity on ``output`` whose backward also sends ``scale`` (ones * scale) into ``aux_loss``: the auxiliary loss joins the
    backward pass without being summed into the objective. ``scale`` is the factor the main loss is backpropagated with.
    """

    scale: float = 1.0

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor):
        ctx.save_for_backward(aux_loss.float())
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (aux_loss,) = ctx.saved_tensors
        return grad_output, torch.ones_like(aux_loss) * AuxLossAutoScaler.scale


def set_aux_loss_scale(scale: float) -> None:
    AuxLossAutoScaler.scale = float(scale)


class _SumOverGroup(torch.autograd.Function):
    """Sum of ``x`` over ``group`` in forward; the backward is the identity. The aux loss of a sequence-sharded sample is a function of
    the sum of every shard's scores; each shard's rank injects the gradient of that one aux value into its own local scores only (the
    other shards inject theirs), so a summing backward would count each shard's contribution ``cp`` times."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: Any):
        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad, None


# --------------------------------------------------------------------------------------------- router


@dataclass(frozen=True)
class TokenChoiceConfig:
    num_experts: int
    top_k: int
    score_func: str = "softmax"
    norm_topk_prob: bool = False
    route_scale: float = 1.0
    aux_loss_coeff: float = 0.0
    bias_update_factor: float = 0.0

    def __post_init__(self) -> None:
        if self.score_func not in SCORE_FUNCS:
            raise ValueError(f"score_func must be one of {SCORE_FUNCS}, got {self.score_func!r}")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError(f"top_k {self.top_k} must be in [1, num_experts {self.num_experts}]")
        if self.aux_loss_coeff < 0 or self.bias_update_factor < 0:
            raise ValueError("aux_loss_coeff and bias_update_factor must be >= 0")


class TokenChoiceGate(nn.Module):
    """Softmax / sigmoid top-k router. ``forward(x [T, H]) -> (weights [T, k] fp32, indices [T, k] int64, aux_loss | None)``."""

    def __init__(self, hidden: int, cfg: TokenChoiceConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.weight = nn.Parameter(torch.empty(cfg.num_experts, hidden))
        nn.init.normal_(self.weight, std=0.02)
        # non-trainable, selection only, fp32, persistent (checkpointed); present whenever the update is on
        self.register_buffer("e_score_correction_bias", torch.zeros(cfg.num_experts, dtype=torch.float32))
        self._cumulative_load: Optional[torch.Tensor] = None
        self.last_aux_loss: Optional[torch.Tensor] = None
        #: the context-parallel group when the rank holds a sequence shard of its sample (equal shards): the aux-loss statistics are
        #: then those of the whole sequence. ``None`` without CP. Set by ``apply_token_choice_ep`` / ``TokenChoiceCallback``.
        self.cp_group: Any = None

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.weight.float())
        if self.cfg.score_func == "softmax":
            return logits.softmax(dim=-1)
        return torch.sigmoid(logits)

    def forward(self, x: torch.Tensor):
        cfg = self.cfg
        scores = self.scores(x)  # [T, E] fp32, the "original" scores
        select = (
            scores.detach() + self.e_score_correction_bias if cfg.bias_update_factor > 0 else scores.detach()
        )
        indices = torch.topk(select, cfg.top_k, dim=-1).indices
        weights = scores.gather(1, indices)
        if cfg.norm_topk_prob and cfg.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * cfg.route_scale
        load = None
        if cfg.bias_update_factor > 0 or cfg.aux_loss_coeff > 0:
            load = torch.bincount(indices.flatten(), minlength=cfg.num_experts)
        if cfg.bias_update_factor > 0 and self.training:
            # out of place: an in-place add on module state trips activation-checkpoint recompute
            self._cumulative_load = load if self._cumulative_load is None else self._cumulative_load + load
        aux = None
        if cfg.aux_loss_coeff > 0 and self.training:
            aux = self.aux_loss(scores, load)
            weights = AuxLossAutoScaler.apply(weights, cfg.aux_loss_coeff * aux)
            self.last_aux_loss = aux.detach()
            aux = aux.detach()
        return weights, indices, aux

    def aux_loss(self, scores: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        """``sum_i f_i P_i`` (see the module docstring), fp32, over the rank's tokens; over the whole sequence of the sample when the
        rank holds a CP shard (loads and score sums are summed over the CP group, the token count is ``T * cp``).
        """
        n_tokens = max(scores.shape[0], 1)
        load = load.float()
        score_sum = scores.float().sum(dim=0)
        if self.cp_group is not None and dist.is_initialized():
            n_tokens *= dist.get_world_size(self.cp_group)
            load = load.clone()
            dist.all_reduce(load, op=dist.ReduceOp.SUM, group=self.cp_group)
            score_sum = _SumOverGroup.apply(score_sum, self.cp_group)
        f = load * self.cfg.num_experts / (self.cfg.top_k * n_tokens)
        return (f * (score_sum / n_tokens)).sum()

    @torch.no_grad()
    def update_bias(self, group: Any = None) -> None:
        """After the optimizer step: sum the step's expert counts over ``group`` (every rank holding tokens of the batch: data-parallel x
        context-parallel, ``ParallelMesh.data_cp_group``; ``None`` = this process only)
        and do ``bias += factor * sign(mean(load) - load)``. The counts are cleared."""
        if self.cfg.bias_update_factor <= 0:
            return
        if self._cumulative_load is None:
            raise RuntimeError(
                "the gate bias cannot be updated before any training forward counted the expert load"
            )
        load = self._cumulative_load.float()
        self._cumulative_load = None
        if group is not None and dist.is_initialized():
            dist.all_reduce(load, op=dist.ReduceOp.SUM, group=group)
        self.e_score_correction_bias.add_(torch.sign(load.mean() - load) * self.cfg.bias_update_factor)


# --------------------------------------------------------------------------------------------- expert compute seam


def experts_loop(
    x: torch.Tensor, counts: List[int], w_up: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """One matmul pair per expert on its contiguous rows. ``x [N, H]`` is grouped by expert (``counts[e]`` rows each),
    ``w_up [L, H, 2I]``, ``w_down [L, I, H]``. An expert with no rows still runs (zero rows: a zero gradient, not ``None``).
    """
    outs = []
    for e, piece in enumerate(x.split(counts, dim=0)):
        gate, up = torch.matmul(piece, w_up[e]).chunk(2, dim=-1)
        outs.append(torch.matmul(F.silu(gate) * up, w_down[e]))
    return torch.cat(outs, dim=0)


def turbo_grouped_gemm() -> Callable[..., torch.Tensor]:
    """Primus-Turbo's public ``grouped_gemm(a, b, group_lens, group_offs, trans_b)`` wrapped with the dtype check. Raises
    ``ImportError`` when Turbo or the op is missing (tests replace this function with a reference)."""
    from primus_turbo.pytorch.ops import grouped_gemm  # noqa: PLC0415

    def run(a, b, group_lens, group_offs):
        if a.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"expert_backend: grouped_mm needs bf16 / fp16 expert inputs (Turbo grouped_gemm), got {a.dtype}; "
                "run under bf16 or use expert_backend: loop"
            )
        return grouped_gemm(a, b.to(a.dtype), group_lens, group_offs, trans_b=False)

    return run


def require_grouped_mm() -> None:
    """The setup refusal: ``expert_backend: grouped_mm`` without a usable Primus-Turbo ``grouped_gemm``."""
    try:
        turbo_grouped_gemm()
    except ImportError as exc:
        raise ValueError(
            "primus_diffusion_moe.expert_backend: grouped_mm needs Primus-Turbo's grouped_gemm "
            f"(primus_turbo.pytorch.ops.grouped_gemm), which is not importable here ({exc}); use expert_backend: loop"
        ) from exc


def experts_grouped_mm(
    x: torch.Tensor, counts: List[int], w_up: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """Same contract as ``experts_loop`` with two Turbo grouped GEMMs (up, then down after the SwiGLU). An empty group is passed
    through as a zero-length group (the gradient of its weight is then Turbo's to produce; not validated on a GPU here).
    """
    gg = turbo_grouped_gemm()
    lens = torch.tensor(counts, dtype=torch.int64, device=x.device)
    offs = torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)])
    gate, up = gg(x, w_up, lens, offs).chunk(2, dim=-1)
    return gg(F.silu(gate) * up, w_down, lens, offs)


#: the backend seam: ``name -> fn(x_expert_major, counts, w_up, w_down)``.
EXPERT_COMPUTE: Dict[str, Callable[..., torch.Tensor]] = {
    "loop": experts_loop,
    "grouped_mm": experts_grouped_mm,
}


# --------------------------------------------------------------------------------------------- variable-split all-to-all


class _SplitAllToAll(torch.autograd.Function):
    """``all_to_all_single`` along dim 0 with ``input_split_sizes`` / ``output_split_sizes`` (host lists). Its backward is the same
    all-to-all with the two lists swapped."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, group: Any, in_splits: List[int], out_splits: List[int]
    ) -> torch.Tensor:
        ctx.group, ctx.in_splits, ctx.out_splits = group, in_splits, out_splits
        x = x.contiguous()
        out = torch.empty((sum(out_splits),) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        dist.all_to_all_single(
            out, x, output_split_sizes=out_splits, input_split_sizes=in_splits, group=group
        )
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        grad = grad.contiguous()
        out = torch.empty((sum(ctx.in_splits),) + tuple(grad.shape[1:]), dtype=grad.dtype, device=grad.device)
        dist.all_to_all_single(
            out, grad, output_split_sizes=ctx.in_splits, input_split_sizes=ctx.out_splits, group=ctx.group
        )
        return out, None, None, None


def split_all_to_all(
    x: torch.Tensor, group: Any, in_splits: List[int], out_splits: List[int]
) -> torch.Tensor:
    return _SplitAllToAll.apply(x, group, list(in_splits), list(out_splits))


def exchange_counts(
    counts: torch.Tensor, group: Any, ep: int
) -> Tuple[List[int], List[int], List[List[int]]]:
    """``counts [E]`` (this rank's tokens per global expert). One small ``all_to_all_single`` gives, for every source rank, its counts
    for this rank's ``E/ep`` experts; then the **one host sync** of the token-choice path (``.tolist()``) turns the counts into split
    sizes. Returns ``(send_per_rank [ep], recv_per_rank [ep], recv_per_source_expert [ep][E/ep])``."""
    local = counts.numel() // ep
    recv = torch.empty_like(counts)
    dist.all_to_all_single(recv, counts.contiguous(), group=group)  # equal splits of ``local`` entries
    packed = torch.cat([counts.view(ep, local).sum(dim=1), recv.view(ep, local).flatten()])
    host = packed.tolist()  # the single host sync of the token-choice dispatch
    send = host[:ep]
    matrix = [host[ep + s * local : ep + (s + 1) * local] for s in range(ep)]
    return send, [sum(row) for row in matrix], matrix


# --------------------------------------------------------------------------------------------- experts and block


class TokenChoiceExperts(nn.Module):
    """Packed SwiGLU experts ``gate_up_proj [E, H, 2I]``, ``down_proj [E, I, H]`` (same layout and names as the expert-choice
    ``SwiGLUExperts``) with a token-choice dispatch. ``forward(x [T, H], weights [T, k], indices [T, k]) -> [T, H]``.

    Without EP (``_ep_group is None``) the same code runs with no exchange (the single-process reference path of the tests is
    independent of it: a dense per-token loop). ``apply_token_choice_ep`` wraps the weights as ``Shard(0)`` DTensors.
    """

    def __init__(self, num_experts: int, hidden: int, inter: int, backend: str = "loop") -> None:
        super().__init__()
        if backend not in EXPERT_COMPUTE:
            raise ValueError(
                f"expert compute backend must be one of {sorted(EXPERT_COMPUTE)}, got {backend!r}"
            )
        if backend == "grouped_mm":
            require_grouped_mm()
        self.num_experts, self.backend = num_experts, backend
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, hidden, 2 * inter))
        self.down_proj = nn.Parameter(torch.empty(num_experts, inter, hidden))
        nn.init.normal_(self.gate_up_proj, std=0.02)
        nn.init.normal_(self.down_proj, std=0.02)
        self._ep_group: Any = None
        self._ep_size = 1

    def _local_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        up, down = self.gate_up_proj, self.down_proj
        return (up.to_local() if hasattr(up, "to_local") else up), (
            down.to_local() if hasattr(down, "to_local") else down
        )

    def forward(self, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        ep, experts = self._ep_size, self.num_experts
        local = experts // ep
        n_tokens, hidden = x.shape
        k = indices.shape[1]
        flat_expert = indices.reshape(-1)
        order = torch.argsort(flat_expert, stable=True)  # (token, slot) pairs grouped by expert
        token_of = (torch.arange(n_tokens, device=x.device).repeat_interleave(k))[order]
        rows = x[token_of]  # [T*k, H], expert-major
        counts = torch.bincount(flat_expert, minlength=experts)
        w_up, w_down = self._local_weights()
        if self._ep_group is None or ep == 1:
            out = EXPERT_COMPUTE[self.backend](rows, counts.tolist(), w_up, w_down)
        else:
            send, recv, matrix = exchange_counts(counts, self._ep_group, ep)
            got = split_all_to_all(
                rows, self._ep_group, send, recv
            )  # [sum recv, H]: source-major, expert-major inside
            # regroup by local expert: expert j = the j-th chunk of every source
            sizes = [c for row in matrix for c in row]  # (source, expert) chunks of ``got``
            chunks = got.split(sizes, dim=0)
            by_expert = [chunks[s * local + j] for j in range(local) for s in range(ep)]
            out_e = EXPERT_COMPUTE[self.backend](
                torch.cat(by_expert, dim=0),
                [sum(matrix[s][j] for s in range(ep)) for j in range(local)],
                w_up,
                w_down,
            )
            pieces = out_e.split([matrix[s][j] for j in range(local) for s in range(ep)], dim=0)
            back = torch.cat(
                [pieces[j * ep + s] for s in range(ep) for j in range(local)], dim=0
            )  # (source, expert) order
            out = split_all_to_all(back, self._ep_group, recv, send)  # reverse: swapped splits
        weighted = out * weights.reshape(-1)[order].unsqueeze(-1).to(out.dtype)
        y = torch.zeros(n_tokens, hidden, dtype=out.dtype, device=x.device)
        return y.index_add(0, token_of, weighted).type_as(x)


class TokenChoiceMoE(nn.Module):
    """``gate`` + ``experts`` + an optional replicated ``shared_expert``. ``forward(x [T, H]) -> ([T, H], aux_loss | None)``."""

    def __init__(
        self,
        hidden: int,
        inter: int,
        cfg: TokenChoiceConfig,
        shared_expert: Optional[nn.Module] = None,
        backend: str = "loop",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.gate = TokenChoiceGate(hidden, cfg)
        self.experts = TokenChoiceExperts(cfg.num_experts, hidden, inter, backend)
        self.shared_expert = shared_expert

    def forward(self, x: torch.Tensor):
        weights, indices, aux = self.gate(x)
        y = self.experts(x, weights, indices)
        if self.shared_expert is not None:
            y = y + self.shared_expert(x)
        return y, aux


# --------------------------------------------------------------------------------------------- EP wiring and the trainer hook


def token_choice_moes(model: nn.Module) -> List[TokenChoiceMoE]:
    return [m for m in model.modules() if isinstance(m, TokenChoiceMoE)]


def apply_token_choice_ep(model: nn.Module, ep_mesh: Any, cp_group: Any = None) -> nn.Module:
    """Distribute the experts of every ``TokenChoiceMoE`` over the ``ep`` axis (``Shard(0)`` DTensors, full or local-slice
    parameters, as ``ep.apply_ep``) and switch the dispatch on. ``cp_group``: the context-parallel group of the ranks (the gates then
    take their aux-loss statistics over the whole sequence). In place; returns the model."""
    from primus.backends.diffusion.diffusers.distributed.ep import (
        distribute_expert_params,
    )

    ep_axis = ep_mesh["ep"]
    ep = ep_axis.size()
    layers = token_choice_moes(model)
    if not layers:
        raise ValueError(f"{type(model).__name__} has no TokenChoiceMoE block: nothing to expert-parallelise")
    for moe in layers:
        experts = moe.experts
        if experts._ep_group is not None:
            raise RuntimeError("expert parallelism was already applied to this model")
        if experts.num_experts % ep:
            raise ValueError(
                f"num_experts {experts.num_experts} is not divisible by parallelism.ep_size {ep}"
            )
        distribute_expert_params(experts, ep_axis, ep)
        experts._ep_group = ep_axis.get_group()
        experts._ep_size = ep
        moe.gate.cp_group = cp_group
    return model


class TokenChoiceCallback:
    """Trainer hooks of the token-choice mode: the aux-loss gradient scale before each step and the gate bias update after each
    optimizer step. No-op for a model without ``TokenChoiceMoE`` blocks."""

    priority = 100

    def __init__(self) -> None:
        self._gates: List[TokenChoiceGate] = []

    def _find(self, trainer: Any) -> List[TokenChoiceGate]:
        module = getattr(getattr(trainer, "engine", None), "module", None)
        return [m.gate for m in token_choice_moes(module)] if module is not None else []

    def on_train_begin(self, trainer: Any) -> None:
        self._gates = self._find(trainer)
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        pmesh = get_parallel_mesh()
        cp_group = (
            None if pmesh is None else pmesh.cp_group
        )  # a CP shard's gate sees the whole sequence's statistics
        for gate in self._gates:
            gate.cp_group = cp_group

    def on_step_begin(self, trainer: Any, step: int) -> None:
        if self._gates:
            set_aux_loss_scale(1.0 / max(1, int(getattr(trainer, "grad_accum", 1))))

    def on_optimizer_step(self, trainer: Any, step: int) -> None:
        if not self._gates:
            return
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        pmesh = get_parallel_mesh()
        group = None if pmesh is None else pmesh.data_cp_group  # the loads of every dp AND cp rank
        for gate in self._gates:
            gate.update_bias(group)

    def on_step_end(self, trainer: Any, step: int, metrics: Any) -> None:
        pass

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass
