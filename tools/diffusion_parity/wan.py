###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Parity harness: the diffusers-path Wan against the native Wan.

The native ``forward_train`` draws its own noise and timesteps, so the harness drives the native DiT
directly (``WanModel.forward``) with identical inputs: latents, timesteps, text embeddings. Diffusers
weights are converted with ``utils/checkpoint_convert.wan_diffusers_to_native``. Read-only use of the
native code.

Scope: T2V only. The native I2V path (amdb_sampling) feeds sigma in [0, 1] to the DiT unscaled, whereas
``predict`` scales by 1000, so an I2V comparison would differ from step one. Unequal text lengths within a
batch, ``image_embeds`` and the 2-D TI2V timestep are not exercised.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

import torch
from diffusion_parity.trajectory import StepResult, Variant


def native_config_from_diffusers(cfg, text_len: int = 512) -> dict:
    """Constructor kwargs of the native ``WanModel`` matching a diffusers ``WanTransformer3DModel.config``."""
    heads, hdim = cfg.num_attention_heads, cfg.attention_head_dim
    return dict(
        model_type="t2v" if cfg.image_dim is None else "i2v",
        patch_size=tuple(cfg.patch_size),
        text_len=text_len,
        in_dim=cfg.in_channels,
        dim=heads * hdim,
        ffn_dim=cfg.ffn_dim,
        freq_dim=cfg.freq_dim,
        text_dim=cfg.text_dim,
        out_dim=cfg.out_channels,
        num_heads=heads,
        num_layers=cfg.num_layers,
        qk_norm=cfg.qk_norm is not None,
        cross_attn_norm=cfg.cross_attn_norm,
        eps=cfg.eps,
    )


def build_native_from_diffusers(model, text_len: int = 512):
    """A native ``WanModel`` holding the same weights as a diffusers-format Wan model."""
    from primus.backends.diffusion.models.wan.wan_dit import WanModel
    from primus.backends.diffusion.utils.checkpoint_convert import (
        wan_diffusers_to_native,
    )

    native = WanModel(**native_config_from_diffusers(model.config, text_len)).to(
        next(model.parameters()).device, next(model.parameters()).dtype
    )
    missing = native.load_state_dict(wan_diffusers_to_native(model.state_dict()), strict=False)
    # buffers the native model computes itself (rope freqs) are not in the checkpoint
    bad = [k for k in missing.missing_keys if "freqs" not in k]
    if bad or missing.unexpected_keys:
        raise RuntimeError(
            f"native/diffusers weight mismatch: missing={bad}, unexpected={missing.unexpected_keys}"
        )
    return native


def native_predict(
    native,
    latents: torch.Tensor,
    sigma: Optional[torch.Tensor],
    text: torch.Tensor,
    timestep: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the native DiT on ``[B,C,F,H,W]`` latents; ``sigma`` in [0,1], ``text`` ``[B,L,D]`` (unpadded). ``timestep``
    (own-sampler lockstep own-sampler variant) is the native model input as the native sampler drew it; it replaces ``sigma * 1000``.
    """
    pt, ph, pw = native.patch_size
    seq = (latents.shape[2] // pt) * (latents.shape[3] // ph) * (latents.shape[4] // pw)
    out = native(
        [x for x in latents],
        timestep if timestep is not None else sigma * 1000,
        [c for c in text],
        seq_len=seq,
    )
    return torch.stack(list(out))


@dataclass
class ParityReport:
    output_max_abs: float
    output_cosine: float
    block_max_rel: List[float] = field(default_factory=list)


def _block_outputs(blocks, run) -> List[torch.Tensor]:
    outs: List[Optional[torch.Tensor]] = [None] * len(blocks)
    handles = [
        b.register_forward_hook(
            lambda m, i, o, k=k: outs.__setitem__(k, (o[0] if isinstance(o, tuple) else o).detach().float())
        )
        for k, b in enumerate(blocks)
    ]
    try:
        run()
    finally:
        for h in handles:
            h.remove()
    return outs


def compare(model, native, latents, sigma, text, text_len: int = 512) -> ParityReport:
    """Output and per-block comparison. ``text`` is padded to ``text_len`` for both, as the pipelines do."""
    pad = text_len - text.shape[1]
    padded = torch.nn.functional.pad(text, (0, 0, 0, pad)) if pad else text
    cond = {"encoder_hidden_states": padded}
    holder = {}

    with torch.no_grad():
        d_blocks = _block_outputs(
            model.blocks, lambda: holder.__setitem__("d", model.predict(latents, sigma, cond))
        )
        n_blocks = _block_outputs(
            native.blocks, lambda: holder.__setitem__("n", native_predict(native, latents, sigma, text))
        )
    d, n = holder["d"].float(), holder["n"].float()
    rel = [((a - b).norm() / b.norm().clamp_min(1e-12)).item() for a, b in zip(d_blocks, n_blocks)]
    cos = torch.nn.functional.cosine_similarity(d.flatten(), n.flatten(), dim=0).item()
    return ParityReport((d - n).abs().max().item(), cos, rel)


@torch.no_grad()
def perturb_half_bf16_ulp_(module: torch.nn.Module, seed: int) -> None:
    """The perturbed-rounding floor (N~): add ``U(-1/2, 1/2) * ulp_bf16(theta)`` to every parameter, seeded. Under bf16
    autocast this flips the bf16 rounding of about half the weights by one ulp: a rounding-placement perturbation of
    the size that separates the two Wan implementations, with the same native code."""
    for i, p in enumerate(module.parameters()):
        g = torch.Generator(device=p.device).manual_seed(seed * 100003 + i)
        x = p.detach().abs().float()
        exp = torch.floor(torch.log2(x.clamp_min(torch.finfo(torch.float32).tiny)))
        ulp = torch.where(
            x > 0, torch.pow(2.0, exp - 7), torch.zeros_like(x)
        )  # bf16: 7 explicit mantissa bits
        u = torch.rand(p.shape, generator=g, device=p.device, dtype=torch.float32) - 0.5
        p.add_((u * ulp).to(p.dtype))


@torch.no_grad()
def perturbation_stats(
    theta0: Mapping[str, torch.Tensor], theta: Mapping[str, torch.Tensor]
) -> Dict[str, Any]:
    """perturbation check A2a: how ``perturb_half_bf16_ulp_`` actually changed the parameters. ``ratio = |theta - theta0| / ulp_bf16(theta0)``
    with ``ulp_bf16(x) = 2^(floor(log2 |x|) - 7)`` taken from the unperturbed values (elements with ``theta0 == 0`` have no
    ulp and are counted in ``n_zero``, not scored). Returns ``max_ratio``, ``frac_changed``, ``rms_ratio`` (fp64
    accumulation), element counts and ``param_sum_shift = sum(theta) - sum(theta0)`` (fp64)."""
    n = n_changed = n_zero = 0
    max_ratio = sq = 0.0
    shift = 0.0
    tiny = torch.finfo(torch.float32).tiny
    for k, t0 in theta0.items():
        x0, x1 = t0.detach().float(), theta[k].detach().float()
        shift += float(x1.double().sum()) - float(x0.double().sum())
        ax = x0.abs()
        exp = torch.floor(torch.log2(ax.clamp_min(tiny)))
        ulp = torch.where(ax > 0, torch.pow(2.0, exp - 7), torch.zeros_like(ax))
        ok = ulp > 0
        n_zero += int((~ok).sum())
        ratio = ((x1 - x0).abs()[ok] / ulp[ok]).double()
        if ratio.numel():
            n += ratio.numel()
            n_changed += int((ratio > 0).sum())
            max_ratio = max(max_ratio, float(ratio.max()))
            sq += float((ratio * ratio).sum())
    return {
        "max_ratio": max_ratio,
        "frac_changed": n_changed / n if n else float("nan"),
        "rms_ratio": math.sqrt(sq / n) if n else float("nan"),
        "n_scored": n,
        "n_zero": n_zero,
        "param_sum_shift": shift,
    }


class NativeWanVariant(Variant):
    """The native ``WanModel`` as a lockstep variant: same weights as the diffusers model (``build_native_from_diffusers``), its own
    optimizer, clipping and LR schedule, built the way the native trainer builds them. Read-only use of native code.

    * Forward: ``native_predict`` under the engine's autocast (``autocast_dtype``; ``None`` = no autocast), the global
      native attention backend set immediately before the forward and the backward (it is a module global).
    * Loss: ``F.mse_loss(pred.float(), target.float(), reduction="mean")``, as native ``train_pipeline.compute_loss``,
      without ``training_weight`` (the diffusers example has ``weighting: none``). The diffusers objective takes the mean of the
      per-element losses instead of the fused mean: an ulp-level reduction-order difference.
    * Optimizer: native ``trainers/base.py::_create_optimizer`` default branch (no ``FLUX_*`` env):
      ``torch.optim.AdamW(params, lr, betas, eps, weight_decay, fused=True)``, falling back like native on
      ``TypeError``/``RuntimeError`` (``optimizer_kind`` records which one was built).
    * Clipping: ``trainers/base.py::_clip_grad_norm`` lines 486-526 for plain AdamW (no ``clip_scale``, no
      ``FLUX_LOCAL_ADAMW``): ``get_total_norm(grads, 2.0, foreach=True)`` then ``clip_grads_with_norm_(..., foreach=True)``;
      ``max_grad_norm <= 0`` returns 0.0 without clipping.
    * LR: native ``create_lr_scheduler("constant_with_warmup", warmup_steps, total_steps)``. That function clamps
      ``warmup_steps`` to ``total_steps``, so pass ``total_steps >= warmup_steps`` or the schedule differs from that of diffusers.
    """

    def __init__(
        self,
        name: str,
        model,
        *,
        attention_backend: str,
        lr: float = 1e-5,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        warmup_steps: int = 10,
        total_steps: int = 50,
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
        text_len: int = 512,
        fused: bool = True,
        activation_checkpointing: bool = False,
        sdpa_kernel: Optional[str] = None,
        perturb_seed: Optional[int] = None,
    ):
        from primus.backends.diffusion.attention import (
            AITER_FLASH_ATTN_AVAILABLE,
            set_attention_backend,
        )
        from primus.backends.diffusion.trainers.base import create_lr_scheduler

        if attention_backend == "flash_attn_aiter" and not AITER_FLASH_ATTN_AVAILABLE:
            raise RuntimeError("attention_backend='flash_attn_aiter' but aiter is not available")
        if sdpa_kernel not in (None, "flash", "efficient"):
            raise ValueError(f"sdpa_kernel must be None, 'flash' or 'efficient', got {sdpa_kernel!r}")
        if sdpa_kernel and attention_backend != "sdpa":
            raise ValueError("sdpa_kernel only applies to attention_backend='sdpa'")
        self.name = name
        self.attention_backend = attention_backend
        self.sdpa_kernel = sdpa_kernel
        self._set_backend = set_attention_backend
        if attention_backend == "flash_attn_aiter" and next(model.parameters()).dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            # native self-attention passes dtype=self.q.weight.dtype and the aiter path asserts a half dtype, so aiter
            # attention cannot run on fp32 master weights; native does not hit it because its FSDP2 policy holds bf16 params
            raise RuntimeError(
                "attention_backend='flash_attn_aiter' cannot run on fp32 master weights (native attention passes "
                "dtype=fp32 and the aiter path asserts bf16/fp16): fallback is native_sdpa_eff"
            )
        self.native = build_native_from_diffusers(model, text_len)
        self.native.train()
        self.perturbed = perturb_seed is not None
        if self.perturbed:
            perturb_half_bf16_ulp_(self.native, perturb_seed)
        if activation_checkpointing:
            self.native.gradient_checkpointing = True  # the native trainer sets this attribute
        self.autocast_dtype = autocast_dtype
        self.max_grad_norm = float(max_grad_norm)
        params = [p for p in self.native.parameters() if p.requires_grad]
        kwargs = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)
        self.optimizer_kind = "fused"
        try:
            if not fused:
                raise TypeError("foreach requested")
            self.optimizer = torch.optim.AdamW(params, **kwargs, fused=True)
        except (TypeError, RuntimeError):
            self.optimizer_kind = "foreach"
            try:
                self.optimizer = torch.optim.AdamW(params, **kwargs, foreach=True)
            except (TypeError, RuntimeError):
                self.optimizer_kind = "default"
                self.optimizer = torch.optim.AdamW(params, **kwargs)
        self.lr_scheduler = create_lr_scheduler(
            self.optimizer, "constant_with_warmup", int(warmup_steps), int(total_steps)
        )
        self._device = next(self.native.parameters()).device

    def lr_now(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def attention_context(self):
        """The attention selection of this variant: the native global backend, plus the forced SDPA kernel if any."""
        self._set_backend(self.attention_backend)
        if self.sdpa_kernel is None or self._device.type != "cuda":  # a forced kernel is a GPU selection
            return contextlib.nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION if self.sdpa_kernel == "flash" else SDPBackend.EFFICIENT_ATTENTION]
        )

    def _autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self._device.type, dtype=self.autocast_dtype)

    def _clip_grad_norm(self) -> float:
        """Mirror of native ``_clip_grad_norm`` for plain AdamW (trainers/base.py:486-526); returns the pre-clip norm."""
        if self.max_grad_norm <= 0:
            return 0.0
        parameters = [p for p in self.native.parameters() if p.grad is not None]
        if not parameters:
            return 0.0
        grads = [p.grad for p in parameters]
        norm = torch.nn.utils.get_total_norm(grads, norm_type=2.0, foreach=True)
        torch.nn.utils.clip_grads_with_norm_(parameters, self.max_grad_norm, norm, foreach=True)
        return float(norm)

    def step(self, xt, sigma, target, conditioning) -> StepResult:
        text = conditioning["encoder_hidden_states"]
        with self.attention_context(), self._autocast():
            pred = native_predict(self.native, xt, sigma, text)
            loss = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="mean")
        with self.attention_context():  # again before the backward (the native backend is a module global)
            loss.backward()
        gn = self._clip_grad_norm()
        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return StepResult(float(loss.detach()), gn, float(self.lr_scheduler.get_last_lr()[0]))

    def named_state(self) -> Mapping[str, torch.Tensor]:
        return dict(self.native.named_parameters())

    def info(self) -> Dict[str, Any]:
        return {
            "optimizer": f"AdamW({self.optimizer_kind})",
            "attention_backend": self.attention_backend,
            "sdpa_kernel": self.sdpa_kernel,
            "autocast": str(self.autocast_dtype),
            "gradient_checkpointing": bool(self.native.gradient_checkpointing),
        }
