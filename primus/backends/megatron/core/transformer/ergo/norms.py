###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo norms and the learned residual gate (fp32 math, plain weights).

HF ``modeling_ergo``:

* ``ErgoRMSNorm``: ``F.rms_norm(x.float(), w.float(), eps)`` rounded to the input dtype; the
  weight is fp32 and plain (``w``, not ``1 + w``). The pre-norms' fp32 output is then cast to the
  branch dtype (the projections' dtype).
* ``ErgoResidualGate``: ``out = sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w))
  * residual`` in fp32, no clamp, no temperature.

The modules follow Megatron's norm builder signature (``config, hidden_size, eps``) so they drop
into layer specs. Their fp32 parameters stay fp32 through ``Float16Module``'s blanket
``.bfloat16()`` (:class:`KeepFp32Mixin`), as HF's ``_keep_in_fp32_modules_strict``.
"""

import torch
import torch.nn.functional as F
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from torch import nn

from primus.backends.megatron.core.transformer.muse_spark.centered_norm import (
    weighted_rms_norm,
)
from primus.backends.megatron.core.transformer.muse_spark.norms import casts_to_half
from primus.backends.megatron.core.transformer.v4_attention_kernels._triton_common.rmsnorm import (
    fused_rms_norm,
)

__all__ = [
    "ErgoExpertNorm",
    "KeepFp32Mixin",
    "keep_params_fp32",
    "ErgoRMSNorm",
    "ErgoBranchRMSNorm",
    "ErgoGatedResidual",
    "residual_gate_coeffs",
    "rms_normalize",
]


# Set on the fp32 parameters Ergo keeps in a bf16 model. The Ergo optimizer-checkpoint patch
# checks it when it runs, so a non-Ergo model in the same process takes upstream's path.
ERGO_FP32_PARAM_ATTR = "is_ergo_fp32_param"


def mark_fp32_params(model) -> int:
    """Mark every parameter a :class:`KeepFp32Mixin` module keeps fp32; returns how many."""
    n = 0
    for module in model.modules():
        if isinstance(module, KeepFp32Mixin):
            for name in module._ergo_fp32_params:
                p = module._parameters.get(name)
                if p is not None:
                    setattr(p, ERGO_FP32_PARAM_ATTR, True)
                    n += 1
    return n


def has_ergo_fp32_param(params) -> bool:
    return any(getattr(p, ERGO_FP32_PARAM_ATTR, False) for p in params)


def _keep_fp32(config) -> bool:
    return bool(getattr(config, "ergo_keep_fp32_params", True))


class KeepFp32Mixin:
    """Keep the parameters named in ``_ergo_fp32_params`` fp32 through a half cast.

    Only a cast to bf16 / fp16 (``Float16Module``'s ``.bfloat16()``) snapshots the fp32 values
    and restores them after (lossless); device moves and fp32 casts pass straight through.
    Must come before ``nn.Module`` in the MRO."""

    _ergo_fp32_params: tuple = ()

    def _apply(self, fn, *args, **kwargs):
        names = [n for n in self._ergo_fp32_params if self._parameters.get(n) is not None]
        keep = {}
        if names and casts_to_half(fn):
            keep = {n: self._parameters[n].detach().float().clone() for n in names}
        out = super()._apply(fn, *args, **kwargs)
        for n, value in keep.items():
            p = self._parameters.get(n)
            if p is not None and p.dtype != torch.float32:
                p.data = value.to(device=p.device)
        return out


def keep_params_fp32(module: nn.Module, names) -> nn.Module:
    """Give an existing ``module`` (e.g. Megatron's word embedding) :class:`KeepFp32Mixin`
    behaviour for ``names`` by a class swap (its state-dict keys do not change)."""
    cls = type(module)
    if not issubclass(cls, KeepFp32Mixin):
        module.__class__ = type(f"Fp32{cls.__name__}", (KeepFp32Mixin, cls), {})
    module._ergo_fp32_params = tuple(names)
    for n in names:
        p = module._parameters.get(n)
        if p is not None and p.dtype != torch.float32:
            p.data = p.data.float()
    return module


def rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Weightless fp32 RMSNorm of ``x`` over the last dim, returned in fp32."""
    if x.dtype == torch.float32 or not x.is_cuda or x.dim() != 2:
        return F.rms_norm(x.float(), (x.shape[-1],), None, eps)
    return fused_rms_norm(x, None, eps=eps, mid_cast=False, out_dtype=torch.float32)


class ErgoRMSNorm(KeepFp32Mixin, nn.Module):
    """Weighted RMSNorm, fp32 weight and math. ``out_dtype``: the dtype of the output
    (``None``: the input dtype, as HF; the pre-norms pass the branch dtype)."""

    _ergo_fp32_params = ("weight",)

    def __init__(self, config=None, hidden_size: int = None, eps: float = 1e-12, out_dtype=None, **_kw):
        super().__init__()
        size = int(hidden_size or config.hidden_size)
        self.eps = float(eps)
        self.out_dtype = out_dtype
        dtype = torch.float32 if _keep_fp32(config) else getattr(config, "params_dtype", torch.float32)
        self.weight = nn.Parameter(torch.ones(size, dtype=dtype))
        if getattr(config, "sequence_parallel", False):
            setattr(self.weight, "sequence_parallel", True)
        if not _keep_fp32(config):
            self._ergo_fp32_params = ()

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float32 or not x.is_cuda:
            # HF's own formula (fp32 residual stream, CPU): exact
            out = F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)
        else:
            # bf16 input on GPU: fp32 math, rounded once (Primus-Turbo / Triton RMSNorm), on rows
            rows = x.reshape(-1, x.shape[-1])
            out = weighted_rms_norm(rows, self.weight.float(), self.eps).view(x.shape)
        target = self.out_dtype or x.dtype
        return out if out.dtype == target else out.to(target)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class ErgoBranchRMSNorm(ErgoRMSNorm):
    """A pre-norm (input / pre-MLP / final): fp32 norm of the fp32 residual, cast to the branch
    dtype (``config.params_dtype``), as HF ``norm(h).to(o_proj.weight.dtype)``."""

    def __init__(self, config=None, hidden_size: int = None, eps: float = 1e-12, **kw):
        kw.pop("out_dtype", None)
        super().__init__(config, hidden_size, eps, out_dtype=getattr(config, "params_dtype", None), **kw)


def residual_gate_coeffs(weight: torch.Tensor):
    """``(residual_gate, branch_gate)`` of HF ``ErgoResidualGate``, fp32."""
    w = weight.float()
    branch = torch.sigmoid(w)
    residual = torch.sqrt(1.0 + branch) * torch.exp(-0.5 * F.softplus(w))
    return residual, branch


class ErgoGatedResidual(KeepFp32Mixin, nn.Module):
    """Replaces Megatron's bias-dropout-add: ``post_norm(branch)`` (fp32 output) then the learned
    residual gate, in fp32. Called like the bda: ``module(training, fused)((out, bias), residual, p)``."""

    _ergo_fp32_params = ("weight",)

    def __init__(self, config, **_kw):
        super().__init__()
        h = config.hidden_size
        self.post_norm = ErgoRMSNorm(config, h, eps=config.layernorm_epsilon, out_dtype=torch.float32)
        self.init_value = float(getattr(config, "ergo_residual_gate_init", 0.0))
        dtype = torch.float32 if _keep_fp32(config) else config.params_dtype
        self.weight = nn.Parameter(torch.full((h,), self.init_value, dtype=dtype))
        if getattr(config, "sequence_parallel", False):
            setattr(self.weight, "sequence_parallel", True)
        if not _keep_fp32(config):
            self._ergo_fp32_params = ()

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.fill_(self.init_value)

    def gated(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        normed = self.post_norm(branch.float())
        alpha, beta = residual_gate_coeffs(self.weight)
        return (beta * normed + alpha * residual.float()).to(residual.dtype)

    @staticmethod
    def _is_factory_call(args, kwargs) -> bool:
        return not kwargs and len(args) <= 2 and (not args or isinstance(args[0], bool))

    def _bda_factory(self, training=None, fused=None):
        training = self.training if training is None else bool(training)

        def _bda(x_with_bias, residual, prob):
            return self(x_with_bias, residual, prob, training)

        return _bda

    def __call__(self, *args, **kwargs):
        # Megatron calls the bda as ``module(training, fused)(x_with_bias, residual, prob)``
        if self._is_factory_call(args, kwargs):
            return self._bda_factory(*args)
        return super().__call__(*args, **kwargs)

    def forward(self, *args):
        if self._is_factory_call(args, {}):
            return self._bda_factory(*args)
        x_with_bias, residual, prob, training = args
        x, bias = x_with_bias
        if bias is not None:
            x = x + bias
        if training and prob:
            x = F.dropout(x, p=prob, training=True)
        return self.gated(x, residual)


class ErgoExpertNorm(KeepFp32Mixin, nn.Module):
    """One RMSNorm weight row per local expert (fp32), HF ``ErgoExpertNorm``."""

    _ergo_fp32_params = ("weight",)

    def __init__(self, config, num_local_experts: int, ep_group=None, expt_dp_group=None):
        super().__init__()
        self.eps = float(config.layernorm_epsilon)
        keep = bool(getattr(config, "ergo_keep_fp32_params", True))
        dtype = torch.float32 if keep else config.params_dtype
        self.weight = nn.Parameter(torch.ones(num_local_experts, config.hidden_size, dtype=dtype))
        # an expert parameter: its gradient is reduced over the expert data-parallel group
        setattr(self.weight, "allreduce", False)
        if not keep:
            self._ergo_fp32_params = ()
        self._ep_group = ep_group
        self._expt_dp_group = expt_dp_group

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.fill_(1.0)

    def forward(self, x: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        """``round(rms_norm(x.float()) * weight[expert_ids])`` in ``x.dtype``."""
        normed = rms_normalize(x, self.eps)
        return (normed * self.weight.float()[expert_ids]).to(x.dtype)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """``weight`` sharded along the expert axis by EP rank (as the expert linears)."""
        ep = self._ep_group
        ep_rank = ep.rank() if ep is not None else 0
        ep_size = ep.size() if ep is not None else 1
        dp_rank = self._expt_dp_group.rank() if self._expt_dp_group is not None else 0
        axis = len(sharded_offsets)
        return {
            f"{prefix}weight": ShardedTensor.from_rank_offsets(
                f"{prefix}weight",
                self.weight,
                *sharded_offsets,
                (axis, ep_rank, ep_size),
                replica_id=(0, 0, dp_rank),
                prepend_axis_num=axis,
            )
        }
