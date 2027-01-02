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
``scale`` of the main loss (``engine.aux_loss_scale``: the trainer's ``1 / gradient_accumulation_steps``, and ``M / gradient_accumulation_steps``
under the pipeline schedule, which divides all gradients by ``M`` again: ``TokenChoiceCallback`` sets it each step), so it is
weighted exactly like a term ``coeff * aux`` of the per-micro-batch loss. ``aux_loss`` in the return value is detached (for logging).
``primus_diffusion_moe.aux_loss_coeff`` (default 0 = off).

**Aux-loss-free bias.** ``e_score_correction_bias`` is a non-trainable fp32 per-expert buffer (persistent: it is in the model
``state_dict`` and therefore in every checkpoint). ``primus_diffusion_moe.bias_update_factor > 0`` turns the update on: the gate counts
the tokens each expert got (accumulated over the micro-batches of a step), and **after the optimizer step** the trainer hook
(``TokenChoiceCallback.on_optimizer_step``) sums the counts over the data-parallel group and does ``bias += factor * sign(mean(load) -
load)``. The bias is never touched inside forward or backward, so the routing of a step does not depend on that step's own counts.
**Under activation checkpointing** the recompute of a block runs the gate's forward again inside the backward pass. It must neither
route differently nor repeat side effects: (1) ``in_backward()`` marks the recompute, which then does not count the loads, does not
overwrite ``last_aux_loss`` and does not add to the aux sum (before this each count was doubled); (2) ``apply_activation_checkpointing``
wraps every checkpointed block that holds a gate with ``routed_checkpoint`` (a ``checkpoint_fn`` of ``checkpoint_wrapper``): the block's
first forward keeps its top-k result in **its own frame** (one ``RouteFrame`` per checkpoint call, shared with that call's recompute) and
the recompute takes it instead of routing again,
so a bf16 tie or any non-determinism cannot change the per-expert counts (all-to-all split sizes, saved-tensor metadata). Because the
saved routing belongs to the checkpoint and not to the gate, any order of forwards and backwards is right (several forwards before
the first backward, objectives with several forwards); an earlier per-gate LIFO stack was not. The aux-loss injection is a node of the graph whose backward runs once, so it is
not repeated; with CP the recompute re-issues the aux statistics' all-reduce (same on every rank). On GPU (RCCL, fp32) the
token-choice cases against an unsharded reference passed at EP2, EP4 and EP8, the collective and host-sync counts were equal
at EP2, EP4 and EP8 with and without activation checkpointing, and the EP x CP cases (including the checkpointed ones) passed;
the mutant tests ran on CPU only.

**Load-balance metrics** (``primus_diffusion_moe.metrics: off | brief | detailed``, ``metrics_interval``; default off). Names:
``moe/load_max_over_mean`` (worst layer), ``moe/cv_mean``, ``moe/dead_expert_frac_mean`` (the two AutoModel names), ``moe/aux_loss`` (with ``aux_loss_coeff``),
``moe/bias_abs_max`` / ``moe/bias_std`` (with ``bias_update_factor``); ``detailed`` adds ``moe/layer_<i>/<stat>`` (``cv``, ``dead_expert_frac``,
``load_max_over_mean``, ...), ``moe/layer_<i>/tokens`` and the busiest / least
busy ``DETAILED_K`` experts per layer (``moe/layer_<i>/top<j>_expert`` / ``_tokens``, ``.../bottom<j>_...``), a bounded key count
``L * (7 + 4 * DETAILED_K)`` independent of the number of experts. ``<i>`` is the layer's index among the MoE layers of the whole model,
so a slice of a pipeline, which holds only some of them, logs the names the whole model logs for them. Counts are tokens x top-k of the step, summed over micro-batches and over the dp x cp group (one packed
all-reduce shared with the bias update); the aux value is averaged. One host read (``.tolist()``) per report step, in ``on_step_end``.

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
bf16 / fp16 only, so under ``torch.autocast`` the activations and weights are cast to the autocast dtype exactly as a matmul would
(fp32 masters stay fp32); an fp32 input with autocast off raises. ``group_lens`` is built on the device from the device counts (no extra
H2D copy; at ``ep_size`` 1 the grouped backend needs no host sync at all). **Turbo limitation (pull request ``AMD-AGI/Primus-Turbo#764``, commit ``932107e9a``, missing from
``rocm/primus:v26.8`` and ``v26.10``):** with ONE local expert (``num_experts / ep_size == 1``) Turbo takes a dense hipBLASLt path that
aborts on M = 0; ``experts_grouped_mm`` refuses that input (a single local expert that receives no row) with a ``RuntimeError`` that
names the limitation instead of letting the library abort. Multi-expert zero-length groups are the documented Turbo path. Expert-choice routing keeps ``bmm`` (equal counts: grouped GEMM has nothing to add).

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

import contextlib
import inspect
import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from primus.backends.diffusion.diffusers.distributed.pp_overlap import (
    COORDINATOR,
    read_after,
    sync_hook,
)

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


def in_backward() -> bool:
    """True while an autograd backward pass is running on this thread. An activation-checkpoint recompute (non-reentrant or
    reentrant) re-runs the block's forward inside the backward pass, so this is how a forward knows it is a replay and must not repeat
    its side effects (load counts, the logged aux value)."""
    return require_backward_detection()() != -1


_METADATA = threading.local()


@contextlib.contextmanager
def metadata_inference():
    """Mark the forwards inside as torch's pipeline metadata probe (``stage_metadata: dynamic``): torch runs one forward per stage on
    made-up inputs with autograd on, to read shapes. It is not a micro-batch of the step, so a gate must not count it.
    """
    before = getattr(_METADATA, "active", False)
    _METADATA.active = True
    try:
        yield
    finally:
        _METADATA.active = before


def in_metadata_inference() -> bool:
    return bool(getattr(_METADATA, "active", False))


def require_backward_detection() -> Callable[[], int]:
    """``torch._C._current_graph_task_id``: the in-backward test of the recompute. Raises when the running torch lacks it: a silent
    ``False`` would bring back double-counted loads and an unreplayed routing. (Present in torch 2.14 and 2.16.0a0; checked at setup by
    ``apply_activation_checkpointing`` and ``TokenChoiceCallback.on_train_begin``.)"""
    fn = getattr(torch._C, "_current_graph_task_id", None)
    if fn is None:
        raise RuntimeError(
            "token-choice MoE under activation checkpointing needs torch._C._current_graph_task_id (to tell the checkpoint recompute from "
            f"a forward), which this torch ({torch.__version__}) does not have: use expert-choice routing, or a torch that has it"
        )
    return fn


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
        #: the load-balance metrics are on: the gate also counts the loads / aux values when neither the bias nor the aux loss need them
        self.record_stats = False
        self._aux_sum: Optional[torch.Tensor] = None
        self._aux_n = 0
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
        # a forward inside the backward pass is an activation-checkpoint recompute: it must route exactly like the first forward and
        # must not repeat the side effects (counting the loads, the logged aux value); the aux-loss injection is not a side effect
        # (it is a node of the graph whose backward runs once)
        recompute = in_backward()
        # under activation checkpointing (``routed_checkpoint``) the recompute takes the routing its forward saved in its own frame
        frame = current_route_frame()
        if frame is not None and frame.replaying:
            if frame.cursor >= len(frame.saved):
                raise RuntimeError(
                    "the recompute of a checkpointed token-choice block routed more often than its forward: the saved routing "
                    "cannot be matched"
                )
            indices = frame.saved[frame.cursor]
            frame.cursor += 1
        else:
            select = (
                scores.detach() + self.e_score_correction_bias
                if cfg.bias_update_factor > 0
                else scores.detach()
            )
            indices = torch.topk(select, cfg.top_k, dim=-1).indices
            if frame is not None:
                frame.saved.append(indices)
        weights = scores.gather(1, indices)
        if cfg.norm_topk_prob and cfg.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * cfg.route_scale
        load = None
        counting = cfg.bias_update_factor > 0 or self.record_stats
        if counting or cfg.aux_loss_coeff > 0:
            load = _token_counts(indices.flatten(), minlength=cfg.num_experts)
        # a forward without autograd is not a training forward of the step: the pipeline engine's no-grad dry run (stage metadata) must
        # not add a micro-batch to the counts or the aux values; nor must torch's dynamic metadata probe, which runs with autograd on
        step_forward = (
            self.training and not recompute and torch.is_grad_enabled() and not in_metadata_inference()
        )
        if counting and step_forward:
            # out of place: an in-place add on module state trips activation-checkpoint recompute
            self._cumulative_load = load if self._cumulative_load is None else self._cumulative_load + load
        aux = None
        if cfg.aux_loss_coeff > 0 and self.training:
            aux = self.aux_loss(scores, load)
            weights = AuxLossAutoScaler.apply(weights, cfg.aux_loss_coeff * aux)
            aux = aux.detach()
            if step_forward:
                self.last_aux_loss = aux
                if self.record_stats:
                    self._aux_sum = aux if self._aux_sum is None else self._aux_sum + aux
                    self._aux_n += 1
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
    def update_bias(self, group: Any = None, ok: Optional[torch.Tensor] = None) -> None:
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
        self.apply_bias_update(load, ok)

    @torch.no_grad()
    def apply_bias_update(self, load: torch.Tensor, ok: Optional[torch.Tensor] = None) -> None:
        """``bias += ok * factor * sign(mean(load) - load)`` for a load already summed over every token-holding rank. ``ok`` is the
        sync-free engine's device flag of the optimizer step (1 = the parameters moved): a skipped step then adds nothing, with no
        host read."""
        delta = torch.sign(load.mean() - load) * self.cfg.bias_update_factor
        if ok is not None:
            delta = delta * ok.to(device=delta.device, dtype=delta.dtype)
        self.e_score_correction_bias.add_(delta)

    def take_stats(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """``(load [E] int64 summed over this rank's micro-batches, mean aux value of the micro-batches)`` of the step, both cleared
        (``None`` when nothing was counted). Device tensors: no host read."""
        load, self._cumulative_load = self._cumulative_load, None
        aux = None if self._aux_sum is None else self._aux_sum / max(self._aux_n, 1)
        self._aux_sum, self._aux_n = None, 0
        return load, aux

    def reset_step(self) -> None:
        """Drop what a step that never reached its optimizer step (skipped, rolled back, failed) left: counts and aux sums."""
        self._cumulative_load, self._aux_sum, self._aux_n = None, None, 0


# --------------------------------------------------------------------------------------------- expert compute seam


def experts_loop(
    x: torch.Tensor,
    counts: Optional[List[int]],
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One matmul pair per expert on its contiguous rows. ``x [N, H]`` is grouped by expert (``counts[e]`` rows each),
    ``w_up [L, H, 2I]``, ``w_down [L, I, H]``. An expert with no rows still runs (zero rows: a zero gradient, not ``None``).
    """
    outs = []
    for e, piece in enumerate(x.split(counts, dim=0)):
        gate, up = torch.matmul(piece, w_up[e]).chunk(2, dim=-1)
        outs.append(torch.matmul(F.silu(gate) * up, w_down[e]))
    return torch.cat(outs, dim=0)


def autocast_dtype(device: Any) -> Optional[torch.dtype]:
    """The autocast compute dtype of ``device`` when autocast is enabled for it, else ``None``."""
    device_type = torch.device(device).type
    return torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None


def turbo_grouped_gemm() -> Callable[..., torch.Tensor]:
    """Primus-Turbo's public ``grouped_gemm(a, b, group_lens, group_offs, trans_b)`` wrapped with the dtype check. Raises
    an exception when Turbo or the op is missing (tests replace this function with a reference)."""
    from primus_turbo.pytorch.ops import grouped_gemm  # noqa: PLC0415

    def run(a, b, group_lens, group_offs, wgrad_store=None):
        dtype = autocast_dtype(a.device)
        if dtype is not None:  # what ``torch.matmul`` does under autocast: fp32 masters, bf16 / fp16 compute
            a = a.to(dtype)
        if a.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"expert_backend: grouped_mm needs bf16 / fp16 expert inputs (Turbo grouped_gemm), got {a.dtype} with autocast off; "
                "run under autocast / bf16 or use expert_backend: loop"
            )
        w = b.to(a.dtype)
        if wgrad_store is None:
            return grouped_gemm(a, w, group_lens, group_offs, trans_b=False)
        # ``primus_diffusion_pp.defer_wgrad`` (wgrad_store.py): Turbo defers the weight gradient only of a leaf weight, and ``w`` (the cast
        # of the local shard of the parameter) is none. The call gets a throwaway leaf; the store keeps the gradient edge of ``w``, which
        # the W step feeds the result to, so the parameter's chain (cast, to_local, accumulator) runs there as it would in this backward.
        alias = w.detach().requires_grad_(True) if torch.is_grad_enabled() and w.requires_grad else w
        return grouped_gemm(a, alias, group_lens, group_offs, trans_b=False, wgrad_sink=wgrad_store.target(w))

    return run


def require_grouped_mm() -> None:
    """The setup refusal: ``expert_backend: grouped_mm`` without a usable Primus-Turbo ``grouped_gemm``."""
    try:
        turbo_grouped_gemm()
    except Exception as exc:  # noqa: BLE001  (Turbo's import raises RuntimeError on a host without a GPU)
        raise ValueError(
            "primus_diffusion_moe.expert_backend: grouped_mm needs Primus-Turbo's grouped_gemm "
            f"(primus_turbo.pytorch.ops.grouped_gemm), which is not importable here ({type(exc).__name__}: {exc}); use expert_backend: loop"
        ) from exc


def require_wgrad_sink() -> None:
    """The setup refusal of ``primus_diffusion_pp.defer_wgrad: true``: a Primus-Turbo whose ``grouped_gemm`` has no ``wgrad_sink``
    parameter. The call with ``wgrad_sink=`` would otherwise fail with a ``TypeError`` in the first expert forward of the step, on the
    ranks whose stage has a MoE layer, while the other ranks of the pipeline wait in their point-to-point."""
    try:
        from primus_turbo.pytorch.ops import grouped_gemm  # noqa: PLC0415

        params = inspect.signature(grouped_gemm).parameters
    except Exception as exc:  # noqa: BLE001  (Turbo's import raises RuntimeError on a host without a GPU)
        raise ValueError(
            "primus_diffusion_pp.defer_wgrad: true needs Primus-Turbo's grouped_gemm with the wgrad_sink keyword, and "
            f"primus_turbo.pytorch.ops.grouped_gemm cannot be inspected here ({type(exc).__name__}: {exc}); "
            "use defer_wgrad: false with expert_backend: loop"
        ) from exc
    if "wgrad_sink" not in params:
        raise ValueError(
            "primus_diffusion_pp.defer_wgrad: true needs a Primus-Turbo whose grouped_gemm takes wgrad_sink, and the installed "
            "one does not: it is added by the Primus-Turbo pull request 'feat(grouped_gemm): defer the weight gradient of the "
            "grouped ops to a sink with wgrad_sink' (branch feat/grouped_gemm/deferred-wgrad-sink of AMD-AGI/Primus-Turbo, on the "
            "dense wgrad_sink pull request, branch feat/gemm/deferred-wgrad-sink); use a Turbo that includes it, or "
            "defer_wgrad: false with expert_backend: loop"
        )


def experts_grouped_mm(
    x: torch.Tensor,
    counts: Optional[List[int]],
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    lens: Optional[torch.Tensor] = None,
    wgrad_store: Any = None,
) -> torch.Tensor:
    """Same contract as ``experts_loop`` with two Turbo grouped GEMMs (up, then down after the SwiGLU). ``wgrad_store`` (a
    ``wgrad_store.DeferredWgradStore``, set by ``primus_diffusion_pp.defer_wgrad``) defers both weight gradients to the pipeline's W
    step. ``lens`` is the device int64 ``group_lens`` (built from the device counts by the caller: no host copy); ``counts`` (host
    list) is only used to build it when the caller has none. An empty group is a zero-length group (the gradient of its weight is then
    Turbo's to produce; not validated on a GPU here).
    Refuses one local expert with no row (``AMD-AGI/Primus-Turbo#764``, see the module docstring)."""
    if w_up.shape[0] == 1 and x.shape[0] == 0:
        raise RuntimeError(
            "expert_backend: grouped_mm with ONE local expert (num_experts / ep_size == 1) received no token in this step: "
            "Primus-Turbo's single-group dense path aborts on M = 0 unless it includes the fix of the pull request AMD-AGI/Primus-Turbo#764 "
            "(commit 932107e9a), which rocm/primus:v26.8 and v26.10 lack. Use expert_backend: loop, an ep_size with at least "
            "two local experts, or a Turbo with the fix of AMD-AGI/Primus-Turbo#764."
        )
    gg = turbo_grouped_gemm()
    if lens is None:
        lens = torch.tensor(counts, dtype=torch.int64, device=x.device)
    offs = torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)])
    sink = {} if wgrad_store is None else {"wgrad_store": wgrad_store}
    gate, up = gg(x, w_up, lens, offs, **sink).chunk(2, dim=-1)
    return gg(F.silu(gate) * up, w_down, lens, offs, **sink)


#: the backend seam: ``name -> fn(x_expert_major, counts_host | None, w_up, w_down, lens_device)``. A backend listed in ``HOST_FREE_BACKENDS``
#: gets ``counts=None`` at ep_size 1 (no host sync); every other one gets the host list.
EXPERT_COMPUTE: Dict[str, Callable[..., torch.Tensor]] = {
    "loop": experts_loop,
    "grouped_mm": experts_grouped_mm,
}
HOST_FREE_BACKENDS = frozenset({"grouped_mm"})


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


class _OverlappedSplitAllToAll(torch.autograd.Function):
    """:class:`_SplitAllToAll` issued with ``async_op=True`` (the threaded DualPipeV overlap, ``pp_overlap``): the collective is recorded
    with ``COORDINATOR.submit`` and the next ``sync_hook`` of the thread waits for it, in the forward and in the backward alike; it is
    issued inside ``COORDINATOR.issue_scope`` (on an accelerator a stream of its own that waits for the point before the hook's barrier
    only, with the copy and the output buffer). Only a call that is followed by a hook may select it
    (``split_all_to_all(..., overlapped=True)``)."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, group: Any, in_splits: List[int], out_splits: List[int]
    ) -> torch.Tensor:
        ctx.group, ctx.in_splits, ctx.out_splits = group, in_splits, out_splits
        with COORDINATOR.issue_scope(x.device) as scope:  # the copy, the buffer and the issue: see pp_overlap
            x = scope.contiguous(x)
            out = scope.empty((sum(out_splits),) + tuple(x.shape[1:]), x)
            work = dist.all_to_all_single(
                out, x, output_split_sizes=out_splits, input_split_sizes=in_splits, group=group, async_op=True
            )
        COORDINATOR.submit(work, x, out)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        with COORDINATOR.issue_scope(grad.device) as scope:
            grad = scope.contiguous(grad)
            out = scope.empty((sum(ctx.in_splits),) + tuple(grad.shape[1:]), grad)
            work = dist.all_to_all_single(
                out,
                grad,
                output_split_sizes=ctx.in_splits,
                input_split_sizes=ctx.out_splits,
                group=ctx.group,
                async_op=True,
            )
        COORDINATOR.submit(work, grad, out)
        return out, None, None, None


def split_all_to_all(
    x: torch.Tensor, group: Any, in_splits: List[int], out_splits: List[int], overlapped: bool = False
) -> torch.Tensor:
    """Variable-split all-to-all along dim 0. ``overlapped=True`` (a caller whose result is next met by a ``sync_hook``) makes the
    exchange asynchronous while the threaded DualPipeV overlap is installed; otherwise, and always by default, it is the synchronous
    exchange."""
    if overlapped and COORDINATOR.installed:
        return _OverlappedSplitAllToAll.apply(x, group, list(in_splits), list(out_splits))
    return _SplitAllToAll.apply(x, group, list(in_splits), list(out_splits))


def _exchange_counts_overlapped(
    counts: torch.Tensor, group: Any, ep: int, local: int
) -> Tuple[List[int], List[int], List[List[int]], torch.Tensor]:
    """:func:`exchange_counts` with the count all-to-all asynchronous and its host read waiting for that exchange alone
    (``pp_overlap.read_after``): the synchronous read waits for the thread's whole stream, which is shared with the other thread.
    """
    with COORDINATOR.issue_scope(counts.device) as scope:
        send_buffer = scope.contiguous(counts)
        recv = scope.empty(counts.shape, counts)
        work = dist.all_to_all_single(recv, send_buffer, group=group, async_op=True)
    host = read_after(
        work,
        counts.device,
        lambda: torch.cat([counts.view(ep, local).sum(dim=1), recv.view(ep, local).flatten()]),
    )
    send = host[:ep]
    matrix = [host[ep + s * local : ep + (s + 1) * local] for s in range(ep)]
    return send, [sum(row) for row in matrix], matrix, recv.view(ep, local).sum(dim=0)


def _token_counts(index: torch.Tensor, minlength: int) -> torch.Tensor:
    """``torch.bincount(index, minlength=minlength)`` for an ``index`` in ``[0, minlength)``. While the threaded DualPipeV overlap's
    coordinator is installed it is a scatter-add into a tensor of the fixed size instead: ``bincount`` sizes its output from the data,
    which reads the maximum on the host and so drains the stream the two threads share (twice per layer forward, before the hook A);
    the scatter-add does not. Integer counts, so the two are bitwise equal."""
    if COORDINATOR.installed:
        index = index.to(torch.long)
        return torch.zeros(minlength, dtype=torch.long, device=index.device).scatter_add_(
            0, index, torch.ones_like(index)
        )
    return torch.bincount(index, minlength=minlength)


def exchange_counts(
    counts: torch.Tensor, group: Any, ep: int, overlapped: bool = False
) -> Tuple[List[int], List[int], List[List[int]], torch.Tensor]:
    """``counts [E]`` (this rank's tokens per global expert). One small ``all_to_all_single`` gives, for every source rank, its counts
    for this rank's ``E/ep`` experts; then the **one host sync** of the token-choice path (``.tolist()``) turns the counts into split
    sizes. Returns ``(send_per_rank [ep], recv_per_rank [ep], recv_per_source_expert [ep][E/ep], local_lens [E/ep])`` where ``local_lens``
    is the device int64 tensor of rows per local expert (the ``group_lens`` of a grouped GEMM, no host copy).
    """
    local = counts.numel() // ep
    if overlapped and COORDINATOR.installed:
        return _exchange_counts_overlapped(counts, group, ep, local)
    recv = torch.empty_like(counts)
    dist.all_to_all_single(recv, counts.contiguous(), group=group)  # equal splits of ``local`` entries
    packed = torch.cat([counts.view(ep, local).sum(dim=1), recv.view(ep, local).flatten()])
    host = packed.tolist()  # the single host sync of the token-choice dispatch
    send = host[:ep]
    matrix = [host[ep + s * local : ep + (s + 1) * local] for s in range(ep)]
    return send, [sum(row) for row in matrix], matrix, recv.view(ep, local).sum(dim=0)


# --------------------------------------------------------------------------------------------- experts and block


class TokenChoiceExperts(nn.Module):
    """Packed SwiGLU experts ``gate_up_proj [E, H, 2I]``, ``down_proj [E, I, H]`` (same layout and names as the expert-choice
    ``SwiGLUExperts``) with a token-choice dispatch. ``forward(x [T, H], weights [T, k], indices [T, k]) -> [T, H]``.

    Without EP (``_ep_group is None``) the same code runs with no exchange (the single-process reference path of the tests is
    independent of it: a dense per-token loop). ``apply_token_choice_ep`` wraps the weights as ``Shard(0)`` DTensors.
    """

    #: the dispatch and the combine are bracketed with ``pp_overlap.sync_hook`` (the threaded DualPipeV overlap meets here; identity
    #: otherwise); under that overlap the count exchange, the dispatch and the combine are asynchronous, the dispatch and the combine
    #: waited for by the next hook and the count read waiting for its own exchange only
    overlap_hooks = True

    #: the deferred weight gradients' sink of this module's stage (``wgrad_store.attach_wgrad_store``; ``None``: not deferred). A class
    #: attribute: the nucleus conversion turns a module into this class in place, without ``__init__``
    wgrad_store: Any = None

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
        dtype = autocast_dtype(x.device)
        if dtype is not None:
            rows = rows.to(
                dtype
            )  # dispatch in the compute dtype (a matmul would cast anyway): half the all-to-all bytes of fp32
        counts = _token_counts(flat_expert, minlength=experts)
        w_up, w_down = self._local_weights()
        compute = EXPERT_COMPUTE[self.backend]
        sink = (
            {"wgrad_store": self.wgrad_store}
            if self.wgrad_store is not None and self.backend == "grouped_mm"
            else {}
        )
        if self._ep_group is None or ep == 1:
            host = counts.tolist() if self.backend not in HOST_FREE_BACKENDS else None
            out = compute(rows, host, w_up, w_down, counts, **sink)
        else:
            rows = sync_hook(rows, "A")  # overlap hook points A..D: see pp_overlap
            send, recv, matrix, local_lens = exchange_counts(counts, self._ep_group, ep, overlapped=True)
            got = split_all_to_all(
                rows, self._ep_group, send, recv, overlapped=True
            )  # [sum recv, H]: source-major, expert-major inside
            got = sync_hook(got, "B")
            # regroup by local expert: expert j = the j-th chunk of every source
            sizes = [c for row in matrix for c in row]  # (source, expert) chunks of ``got``
            chunks = got.split(sizes, dim=0)
            by_expert = [chunks[s * local + j] for j in range(local) for s in range(ep)]
            out_e = compute(
                torch.cat(by_expert, dim=0),
                [sum(matrix[s][j] for s in range(ep)) for j in range(local)],
                w_up,
                w_down,
                local_lens,
                **sink,
            )
            pieces = out_e.split([matrix[s][j] for j in range(local) for s in range(ep)], dim=0)
            back = torch.cat(
                [pieces[j * ep + s] for s in range(ep) for j in range(local)], dim=0
            )  # (source, expert) order
            back = sync_hook(back, "C")
            out = split_all_to_all(
                back, self._ep_group, recv, send, overlapped=True
            )  # reverse: swapped splits
            out = sync_hook(out, "D")
        # the k expert outputs of a token are summed in fp32 (the weights are fp32), then cast to the input dtype
        weighted = out.float() * weights.reshape(-1)[order].unsqueeze(-1).float()
        y = torch.zeros(n_tokens, hidden, dtype=torch.float32, device=x.device)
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


def global_layer_indices(moes: Sequence[TokenChoiceMoE]) -> List[int]:
    """The index each layer has among the MoE layers of the whole model: the stamp ``meta_build.stamp_global_layers`` leaves on
    its experts, which a pipeline stage or a slice that holds only some layers keeps. A layer without the stamp (a model not built
    on ``meta``, which holds every layer) takes its position."""
    return [int(getattr(getattr(m, "experts", None), "_global_layer", i)) for i, m in enumerate(moes)]


def set_expert_backend(model: nn.Module, backend: str) -> nn.Module:
    """Set the expert compute backend (``EXPERT_COMPUTE`` key) of every ``TokenChoiceExperts`` of ``model``; ``grouped_mm`` needs Turbo."""
    if backend not in EXPERT_COMPUTE:
        raise ValueError(f"expert compute backend must be one of {sorted(EXPERT_COMPUTE)}, got {backend!r}")
    if backend == "grouped_mm":
        require_grouped_mm()
    for moe in token_choice_moes(model):
        moe.experts.backend = backend
    return model


def set_gate_options(
    model: nn.Module, aux_loss_coeff: Optional[float] = None, bias_update_factor: Optional[float] = None
) -> nn.Module:
    """Set ``aux_loss_coeff`` / ``bias_update_factor`` (``None`` = keep the block's own) on every ``TokenChoiceMoE`` of ``model``: the YAML
    options reach blocks the model built without reading the options."""
    import dataclasses  # noqa: PLC0415

    for moe in token_choice_moes(model):
        changes = {
            k: v
            for k, v in (("aux_loss_coeff", aux_loss_coeff), ("bias_update_factor", bias_update_factor))
            if v is not None
        }
        if changes:
            moe.cfg = moe.gate.cfg = dataclasses.replace(moe.gate.cfg, **changes)
    return model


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


def has_token_choice_gate(module: nn.Module) -> bool:
    return any(isinstance(m, TokenChoiceGate) for m in module.modules())


class RouteFrame:
    """The routing (top-k indices, in call order) of ONE activation-checkpointed forward of a block. ``routed_checkpoint`` makes one per
    call and hands the same object to the forward and to its recompute (the checkpoint stores and re-runs the same closure), so the
    saved routing belongs to that one checkpoint and not to the gate: any interleaving of forwards and backwards is right.
    """

    def __init__(self) -> None:
        self.saved: List[torch.Tensor] = []
        self.cursor = 0
        self.replaying = False


_FRAME = threading.local()


def current_route_frame() -> Optional[RouteFrame]:
    return getattr(_FRAME, "frame", None)


def routed_checkpoint(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Non-reentrant ``torch.utils.checkpoint`` of ``fn`` for a block that holds a ``TokenChoiceGate`` (use as ``checkpoint_fn`` of
    ``checkpoint_wrapper``). The recompute of the block takes the forward's top-k routing instead of routing again (a different top-k
    from a bf16 tie or a changed bias would change the per-expert counts, hence the all-to-all split sizes and the saved-tensor
    metadata). No op is saved or tracked by the dispatcher (a selective-checkpoint policy was tried first and fails under FSDP2: the
    profiler ops of a nested FSDP unit's hooks differ between the forward and the recompute)."""
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    frame = RouteFrame()

    def run(*a: Any, **k: Any) -> Any:
        frame.replaying = in_backward()  # the recompute runs inside the backward pass
        frame.cursor = 0
        if not frame.replaying:
            frame.saved.clear()
        previous = getattr(_FRAME, "frame", None)
        _FRAME.frame = frame
        try:
            return fn(*a, **k)
        finally:
            _FRAME.frame = previous

    return checkpoint(run, *args, use_reentrant=False, **kwargs)


# --------------------------------------------------------------------------------------------- load-balance metrics

METRIC_PREFIX = "moe/"

#: logged names follow AutoModel's ``moe/...`` vocabulary where the statistic is the same (CV, dead-expert fraction); the rest live in the
#: same ``moe/`` namespace. This is the single place that spells the names.
_BRIEF_NAME = {"load_cv": "cv_mean", "empty_expert_frac": "dead_expert_frac_mean"}
_LAYER_STAT_NAME = {"load_cv": "cv", "empty_expert_frac": "dead_expert_frac"}


def brief_metric_name(stat: str) -> str:
    return f"{METRIC_PREFIX}{_BRIEF_NAME.get(stat, stat)}"


def layer_metric_name(layer: int, stat: str) -> str:
    return f"{METRIC_PREFIX}layer_{layer}/{_LAYER_STAT_NAME.get(stat, stat)}"


def balance_stats(
    loads: torch.Tensor, aux: Optional[torch.Tensor], bias: Optional[torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """Per-layer statistics as device tensors (no host read). ``loads [L, E]``: tokens sent to each expert in the step, already
    summed over every token-holding rank (``data_cp_group``); ``aux [L] | None``: the layer's aux-loss value (mean over micro-batches
    and ranks); ``bias [L, E] | None``: the selection bias.

    * ``load_max_over_mean``: ``max_e load / mean_e load`` (1 = balanced; 0 for a layer that got no token);
    * ``load_cv``: ``std_e load / mean_e load`` (population std);
    * ``empty_expert_frac``: fraction of experts that got no token;
    * ``aux_loss``, ``bias_abs_max``, ``bias_std`` when given.
    """
    loads = loads.float()
    mean = loads.mean(dim=1)
    safe = torch.where(mean > 0, mean, torch.ones_like(mean))
    out = {
        "load_max_over_mean": torch.where(mean > 0, loads.max(dim=1).values / safe, torch.zeros_like(mean)),
        "load_cv": torch.where(mean > 0, loads.std(dim=1, unbiased=False) / safe, torch.zeros_like(mean)),
        "empty_expert_frac": (loads == 0).float().mean(dim=1),
    }
    if aux is not None:
        out["aux_loss"] = aux.float()
    if bias is not None:
        out["bias_abs_max"] = bias.float().abs().max(dim=1).values
        out["bias_std"] = bias.float().std(dim=1, unbiased=False)
    return out


#: brief mode: how the per-layer values fold into one number (the worst layer for the imbalance, the mean for the rest)
_BRIEF_FOLD = {
    "load_max_over_mean": "max",
    "load_cv": "mean",
    "empty_expert_frac": "mean",
    "aux_loss": "mean",
    "bias_abs_max": "max",
    "bias_std": "mean",
}


#: ``detailed`` mode: the experts reported per layer are the ``DETAILED_K`` busiest and the ``DETAILED_K`` least busy (index and tokens),
#: so the number of keys is ``L * (7 + 4 * DETAILED_K)`` whatever the expert count (the all-expert table of ``L * E`` keys was 3.2k at
#: 24 x 128 and over 100k at MAGI-2 scale, against MLflow's 1000 metrics per batch call)
DETAILED_K = 3


def metrics_vector(
    stats: Dict[str, torch.Tensor],
    loads: torch.Tensor,
    mode: str,
    layer_ids: Optional[Sequence[int]] = None,
) -> Tuple[List[str], torch.Tensor]:
    """Names and one packed device vector (one host read at report steps) of the metrics of ``mode``: ``brief`` = ``moe/<stat>`` folded
    over layers; ``detailed`` adds, per layer ``i``, ``moe/layer_<i>/<stat>``, the layer's token total ``moe/layer_<i>/tokens`` and the
    ``DETAILED_K`` busiest / least busy experts ``moe/layer_<i>/top<j>_expert`` / ``_tokens`` and ``moe/layer_<i>/bottom<j>_expert`` / ``_tokens``.
    ``layer_ids`` are the indices ``i`` of the rows of ``loads`` (default: their positions); a rank that holds only some of the model's
    layers (a slice of a pipeline) passes the layers' indices in the whole model, so no two ranks log one name for different layers.
    """
    ids = list(range(loads.shape[0])) if layer_ids is None else [int(i) for i in layer_ids]
    if len(ids) != loads.shape[0]:
        raise ValueError(f"{len(ids)} layer indices for the loads of {loads.shape[0]} layers")
    names: List[str] = []
    parts: List[torch.Tensor] = []
    for key, fold in _BRIEF_FOLD.items():
        if key in stats:
            v = stats[key]
            names.append(brief_metric_name(key))
            parts.append((v.max() if fold == "max" else v.mean()).reshape(1))
    if mode == "detailed":
        loads = loads.float()
        k = min(DETAILED_K, loads.shape[1])
        top_v, top_i = loads.topk(k, dim=1)
        bot_v, bot_i = (-loads).topk(k, dim=1)
        bot_v = -bot_v
        total = loads.sum(dim=1)
        for layer, layer_id in enumerate(ids):
            for key, v in stats.items():
                names.append(layer_metric_name(layer_id, key))
                parts.append(v[layer].reshape(1))
            names.append(layer_metric_name(layer_id, "tokens"))
            parts.append(total[layer].reshape(1))
            for tag, vals, idx in (("top", top_v, top_i), ("bottom", bot_v, bot_i)):
                for r in range(k):
                    names.append(layer_metric_name(layer_id, f"{tag}{r}_expert"))
                    parts.append(idx[layer, r].float().reshape(1))
                    names.append(layer_metric_name(layer_id, f"{tag}{r}_tokens"))
                    parts.append(vals[layer, r].reshape(1))
    return names, torch.cat(parts)


def reduce_step_stats(
    gates: List[TokenChoiceGate], group: Any
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Take the step's counts and aux values from every gate and sum / average them over ``group`` (every dp x cp rank) with ONE packed
    all-reduce (loads [L, E] and the aux values [L] in one fp64 tensor, so the loads are exact up to 2**53). Returns ``(loads [L, E]
    summed over the group, aux [L] averaged over the group | None)``. Device tensors, no host read."""
    n_experts = gates[0].cfg.num_experts
    device = gates[0].e_score_correction_bias.device
    taken = [g.take_stats() for g in gates]
    if any(load is None for load, _ in taken):
        raise RuntimeError(
            "the load-balance metrics need a training forward of every token-choice gate in the step"
        )
    loads = torch.stack([load.double() for load, _ in taken])
    has_aux = [aux is not None for _, aux in taken]
    aux = torch.stack(
        [
            aux.double() if aux is not None else torch.zeros((), dtype=torch.float64, device=device)
            for _, aux in taken
        ]
    )
    packed = torch.cat([loads.flatten(), aux])
    size = 1
    if group is not None and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=group)
        size = dist.get_world_size(group)
    loads = packed[: len(gates) * n_experts].view(len(gates), n_experts)
    aux = packed[len(gates) * n_experts :] / size
    return loads, (aux if all(has_aux) else None)


def pipeline_metrics(
    stats: Optional[Dict[str, torch.Tensor]], pp_group: Any, device: Any
) -> Tuple[List[str], torch.Tensor]:
    """The ``brief`` metrics of a pipelined run: every stage folds the per-layer values of its own MoE layers (``stats``: ``balance_stats``
    of the stage, ``None`` for a stage without a MoE layer) into ``(sum, layer count, max)`` per statistic, and two small all-reduces over
    the pipeline group (SUM of sums and counts, MAX of maxima) give the whole model's values: ``max`` for the worst-layer statistics, the
    mean over all layers of all stages for the others. Device tensors; every stage calls it at every report step (a stage without gates
    contributes zeros; ``device`` is the stage's own), and the keys are the same on every stage. Statistics no stage has are left out.
    """
    keys = list(_BRIEF_FOLD)
    sums = torch.zeros(len(keys), dtype=torch.float64, device=device)
    counts = torch.zeros_like(sums)
    maxes = torch.zeros_like(sums)
    for i, key in enumerate(keys):
        if stats is not None and key in stats:
            v = stats[key].double()
            sums[i], counts[i], maxes[i] = v.sum(), v.numel(), v.max()
    packed = torch.cat([sums, counts])
    dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=pp_group)
    dist.all_reduce(maxes, op=dist.ReduceOp.MAX, group=pp_group)
    names: List[str] = []
    parts: List[torch.Tensor] = []
    n = len(keys)
    # the keys present on any stage: fixed by the YAML (aux coeff, bias factor) and the same on every stage, so no host read is needed to
    # order them; the host read of ``on_step_end`` drops the entries whose count is zero
    for i, key in enumerate(keys):
        value = maxes[i] if _BRIEF_FOLD[key] == "max" else packed[i] / packed[n + i].clamp(min=1)
        names.append(brief_metric_name(key))
        parts.append(value.reshape(1))
        names.append(f"{brief_metric_name(key)}__layers")
        parts.append(packed[n + i].reshape(1))
    return names, torch.cat(parts)


class TokenChoiceCallback:
    """Trainer hooks of the token-choice mode: the aux-loss gradient scale before each step, the gate bias update after each
    optimizer step and the load-balance metrics (``primus_diffusion_moe.metrics``, off by default). No-op for a model without
    ``TokenChoiceMoE`` blocks.

    **Metrics.** At the optimizer step the gates' step counts (counted once per micro-batch forward: the activation-checkpoint recompute
    does not count again) are summed over the dp x cp group with one packed all-reduce (shared with the bias update), the statistics
    are computed on the device, and at report steps (``metrics_interval``) ``on_step_end`` reads them with **one** host copy
    (``.tolist()`` of a vector of a few floats, ``7 + 4 * DETAILED_K`` per layer more in detailed mode) into the step ``metrics`` dict. That read is
    the only host sync of the feature and, as it blocks on the step's
    work. **Not allowed with the sync-free loop** (``on_train_begin`` refuses it; the perf policy pins sync-free off for token-choice anyway). The metrics are identical on every rank (they come from the reduced
    counts). Off: no extra collective, no extra read, nothing counted that the bias / aux loss did not already count.
    """

    priority = 90  # before the metrics callbacks (100): MLflow and the log see the moe/* keys

    def __init__(self) -> None:
        self._gates: List[TokenChoiceGate] = []
        self._layer_ids: List[int] = []
        self.mode = "off"
        self.interval = 1
        self._pending: Optional[Tuple[List[str], torch.Tensor]] = None
        self.last_loads: Optional[torch.Tensor] = (
            None  #: [L, E] device tensor of the last reduced step (tests / debugging)
        )

    def _find(self, trainer: Any) -> List[TokenChoiceGate]:
        module = getattr(getattr(trainer, "engine", None), "module", None)
        moes = token_choice_moes(module) if module is not None else []
        self._layer_ids = global_layer_indices(moes)  # the ``<i>`` of ``moe/layer_<i>/...`` of each gate
        return [m.gate for m in moes]

    def on_train_begin(self, trainer: Any) -> None:
        self._gates = self._find(trainer)
        if self._gates:
            require_backward_detection()  # the AC recompute test; a missing attribute is an error, not a silent fallback
        from primus.backends.diffusion.diffusers.distributed.ep import EpConfig
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        # decided by the router option, not by the gates this rank holds: a dense-only pipeline stage must refuse like the others
        if (self._gates or EpConfig.from_options().router == "token_choice") and getattr(
            trainer, "sync_free", False
        ):
            raise ValueError(
                "the token-choice MoE is refused with the sync-free loop: the expert counts are read on the host in every dispatch "
                "and the load-balance metrics read the device vector (perf.sync_free is pinned off for router: token_choice)"
            )
        cfg = EpConfig.from_options()
        pmesh = get_parallel_mesh()
        # under PP a stage without a MoE layer still takes part in the pipeline-group fold of the metrics (same mode on every stage)
        pipelined = pmesh is not None and pmesh.dims.pp > 1 and cfg.router == "token_choice"
        self.mode, self.interval = (
            (cfg.metrics, cfg.metrics_interval) if (self._gates or pipelined) else ("off", 1)
        )
        cp_group = (
            None if pmesh is None else pmesh.cp_group
        )  # a CP shard's gate sees the whole sequence's statistics
        for gate in self._gates:
            gate.cp_group = cp_group
            gate.record_stats = self.mode != "off"

    def on_step_begin(self, trainer: Any, step: int) -> None:
        if self._gates:
            accum = max(1, int(getattr(trainer, "grad_accum", 1)))
            scale = getattr(getattr(trainer, "engine", None), "aux_loss_scale", None)
            set_aux_loss_scale(scale(accum) if callable(scale) else 1.0 / accum)
            self._pending = None
            for gate in self._gates:
                gate.reset_step()  # what a skipped / rolled-back step left must not leak into this one

    def on_optimizer_step(self, trainer: Any, step: int) -> None:
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        pmesh = get_parallel_mesh()
        pp_group = None if pmesh is None else getattr(pmesh, "pp_group", None)
        if not self._gates and pp_group is None:
            return
        # the loads of every dp AND cp rank of the stage (``data_cp_group`` is the stage's fold under PP; dp_replicate is in it)
        group = None if pmesh is None else pmesh.data_cp_group
        report = self.mode != "off" and step % self.interval == 0
        stats = None
        if self._gates:
            # A step the engine skipped never gets here in the sync loop (it does not fire the hook). In the sync-free loop the host does
            # not know: the engine's device flag gates the bias update (no host read); the load statistics are still reported (the
            # routing of that step happened), as for the lagged loss of a skipped step.
            ok = getattr(getattr(trainer, "engine", None), "last_step_ok", None)
            ok = ok if torch.is_tensor(ok) else None
            flags = {g.cfg.bias_update_factor > 0 for g in self._gates}
            if len(flags) > 1:
                raise ValueError(
                    "primus_diffusion_moe.bias_update_factor must be > 0 on every token-choice gate or on none "
                    f"(got {sorted({g.cfg.bias_update_factor for g in self._gates})})"
                )
            bias_on = flags.pop()
            if (
                bias_on or report
            ):  # nothing reads the reduced counts otherwise (cleared at the next step begin)
                # always the packed path: one fp64 all-reduce for every gate, not one per gate
                loads, aux = reduce_step_stats(self._gates, group)
                self.last_loads = loads
                if bias_on:
                    for gate, load in zip(self._gates, loads):
                        gate.apply_bias_update(load, ok)
                if report:
                    bias = torch.stack([g.e_score_correction_bias for g in self._gates]) if bias_on else None
                    stats = balance_stats(loads, aux, bias)
        if not report:
            return
        if pp_group is None:
            self._pending = metrics_vector(stats, loads, self.mode, self._layer_ids)
        else:
            module = getattr(getattr(trainer, "engine", None), "module", None)
            device = next(module.parameters()).device
            self._pending = pipeline_metrics(stats, pp_group, device)

    def on_step_end(self, trainer: Any, step: int, metrics: Any) -> None:
        if self._pending is None:
            return
        names, vec = self._pending
        self._pending = None
        values = vec.tolist()  # the one host read of the feature (the sync loop only)
        out = dict(zip(names, values))
        for name in [n for n in out if n.endswith("__layers")]:
            layers = out.pop(name)
            if layers == 0:  # a pipelined run: no stage had this statistic
                out.pop(name[: -len("__layers")])
        metrics.update(out)

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass
