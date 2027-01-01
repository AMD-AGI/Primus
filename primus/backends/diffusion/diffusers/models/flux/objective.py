###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``flux_mlperf``: the MLPerf Flux training and evaluation loss (registered objective).

Follows the native Flux flow-matching pipeline (the MLPerf reference recipe), step by step, in the compute dtype
(bfloat16) and in this order:

1. the posterior is sampled **here** from the batch's ``mean`` / ``logvar``: ``x0 = mean + exp(0.5 * logvar) * eps``
   with ``eps`` drawn like ``torch.randn_like(mean)`` (the batch's ``latents`` is the posterior mean and is ignored);
2. ``x0 = (x0 - 0.1159) * 0.3611`` (two roundings, in that order);
3. ``noise = randn_like(x0)``;
4. training: ``t = rand(B)`` drawn in float32 on the **CPU** and cast to the compute dtype; evaluation (the module is in
   ``eval()`` mode, as ``engine.eval_mode()`` leaves it): ``t = timestep_id / 8`` from the batch's ``timestep``;
5. ``x_t = (1 - t) * x0 + t * noise``, ``target = noise - x0``, both packed (2x2) by the model;
6. loss = ``mse(pred.float(), target.float(), sum) / numel``.

Random numbers: with a ``generator`` (the loop passes its per-rank CPU generator, which is checkpointed) the draws are
``eps``, ``noise``, ``t`` in this order from that generator, so a run is reproducible and resumable and every
data-parallel rank draws its own noise. With ``generator=None`` the global RNGs are used exactly as native does (the
device RNG for ``eps`` / ``noise``, the CPU RNG for ``t``). On CUDA the generator path draws on the CPU and moves the
tensors, so the stream differs from native's device stream (statistically the same, not bitwise). On CPU both paths make
the same calls in the same order as native, so they should be bitwise equal to native for equal seeds
(``test_flux_objective.py`` checks the generator use and the loss, not equality with the native model).

The timestep draw is fixed (``t ~ U(0, 1)``), so building the objective refuses the ``primus_diffusion_objective``
options that would select another one (``profile``, ``timestep_draw``, ``timestep_scheme``, ``shift``, ``logit_mean``,
``logit_std``, ``weighting``) instead of ignoring them.

``primus_diffusion_flux.noise_ahead`` (default off): with ``zero1_flat`` and ``all_gather_backend: rccl_sdma`` the host-to-device copies
of a step's noise sit in the copy-engine queue behind the all-gathers the optimizer step launched, and the forward cannot start
before its noise exists (an exposed gather at the start of the forward). With the key on, the draws of the **next** micro-batch are made, and their copies issued,
at the end of this one's ``compute_loss`` (every forward kernel is already enqueued, and the optimizer step that launches the
gathers comes later in host order), then used by the next call. The generator is not advanced by the early draw: the state is
saved before it and put back after it, and the next call moves the generator to the saved after-state when it takes the draws,
so at every point the loop or a checkpoint can observe, the generator holds the state the key-off run holds, and a draw is
used only when the generator is still at the state it was made from and the batch has the shape it was made for (a resume, a
rollback reseed, an evaluation, a ragged last batch all fall back to drawing in place). ``noise`` is drawn in the dtype of the
labels, which is float32 under bf16 autocast (``exp`` runs in float32 there; fp32 master weights), bf16 without: the early draw
asks ``sample_labels`` on empty slices, so it follows the same rule. Every value is bit for bit the key-off value.

The key moves the noise copies only. It helps when the batch is already on the device (``primus_diffusion_data.synthetic.device_resident:
true``, or ``primus_diffusion_data.device_lookahead: true``, which copies the next batch before the optimizer step): otherwise the
engine issues the batch's own pinned copies at the start of ``forward_backward_batch``, after the optimizer step, and they queue behind
the same gathers. ``primus_diffusion_data.prefetch_to_device: true`` does not avoid this: its prefetch thread copies the batch and then
waits on the host for that copy (``ev.synchronize()``), behind the same gathers, so the wait moves to the host and the training thread
still waits for its batch. ``noise_ahead_record()`` reports the early draws made, used and dropped (``run_summary.json``,
``noise_ahead``): a key whose draws are all dropped is a key-off run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux.model import (
    AUTOENCODER_SCALE,
    AUTOENCODER_SHIFT,
)
from primus.backends.diffusion.diffusers.objectives.factory import register_objective
from primus.backends.diffusion.diffusers.objectives.h2d import to_device_async
from primus.backends.diffusion.diffusers.protocols import Batch, LossOutput

EVAL_TIMESTEP_LEVELS = 8  # evaluation timestep ids 0..7 give t = id / 8
#: options of ``primus_diffusion_objective`` this objective does not read (its timestep draw is fixed)
IGNORED_OBJECTIVE_KEYS = (
    "profile",
    "timestep_draw",
    "timestep_scheme",
    "shift",
    "logit_mean",
    "logit_std",
    "weighting",
)

KEY_NOISE_AHEAD = "primus_diffusion_flux.noise_ahead"
options.declare("primus_diffusion_flux", "noise_ahead")  # draw the next micro-batch's noise early (false)


def noise_ahead_from_options() -> bool:
    return options.flag(KEY_NOISE_AHEAD, False)


def _randn(shape: Any, dtype: torch.dtype, device: Any, generator: torch.Generator) -> torch.Tensor:
    """A normal draw on the generator's device, moved to ``device`` through pinned memory."""
    # pinned + non_blocking: a pageable copy would synchronize the compute stream (same values, see objectives/h2d.py)
    return to_device_async(
        torch.randn(shape, generator=generator, device=generator.device, dtype=dtype), device
    )


def _randn_like(x: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    if generator is None:
        return torch.randn_like(x)  # the global RNG of x's device, as native
    return _randn(x.shape, x.dtype, x.device, generator)


def _train_t(bsz: int, device: Any, dtype: torch.dtype, generator: Optional[torch.Generator]) -> torch.Tensor:
    """Training ``t`` ``[B]``: float32 on the CPU generator, then cast and moved (not drawn in bf16 there)."""
    gdevice = generator.device if generator is not None else "cpu"
    t = torch.rand((bsz,), generator=generator, device=gdevice, dtype=torch.float32)
    return to_device_async(t, device, dtype)


@dataclass
class _Ahead:
    """The draws of one micro-batch made early: ``eps``, ``noise`` and ``t`` on the device, the generator state
    they were drawn from (``state``), the state they leave it in (``after``) and what they were drawn for."""

    state: torch.Tensor
    after: torch.Tensor
    shape: Tuple[int, ...]  # the shape of ``mean`` and ``logvar`` (equal), from which the three draws follow
    dtype: torch.dtype  # of ``noise``: the labels' (float32 under autocast)
    device: torch.device
    eps: torch.Tensor
    noise: torch.Tensor
    t: torch.Tensor


class FluxMLPerfObjective:
    def __init__(self, dtype: torch.dtype = torch.bfloat16, noise_ahead: bool = False):
        self.dtype = dtype
        self.noise_ahead = bool(noise_ahead)  #: draw the next micro-batch's noise at the end of this one
        self._ahead: Optional[_Ahead] = None
        #: early draws made, used, and thrown away as stale (a resume, a reseed, another generator, a new shape)
        self.early_drawn = self.early_taken = self.early_dropped = 0

    # ------------------------------------------------------------------------------------------ pieces
    def sample_labels(
        self,
        mean: torch.Tensor,
        logvar: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        eps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Posterior sample in model space, unpacked ``[B, C, H, W]``: steps 1 and 2 of the module docstring.
        ``eps``: the posterior draw, already made (``noise_ahead``); otherwise it is drawn here."""
        mean, logvar = mean.to(self.dtype), logvar.to(self.dtype)
        sample = mean + torch.exp(0.5 * logvar) * (eps if eps is not None else _randn_like(mean, generator))
        return (sample - AUTOENCODER_SHIFT) * AUTOENCODER_SCALE

    def timesteps(
        self, batch: Batch, like: torch.Tensor, training: bool, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """``t`` ``[B]`` in the compute dtype on ``like``'s device."""
        bsz = like.shape[0]
        if training:
            # native: float32 on the CPU generator, then cast and moved (not drawn in bf16 on the device)
            return _train_t(bsz, like.device, self.dtype, generator)
        if "timestep" not in batch:
            raise ValueError("MLPerf FLUX evaluation requires per-sample integer `timestep` metadata.")
        raw = batch["timestep"].to(dtype=torch.int64).reshape(-1)
        bad_count = raw.shape[0] != bsz
        # The data source checks the range on the host, when it builds the batch. By the time the objective runs,
        # ``infer_batch`` has moved the batch to the device, where a value check is a blocking read on every evaluation
        # batch: the values are read only when they are still on the host (a batch that did not come from the source).
        out_of_range = raw.device.type == "cpu" and bool(((raw < 0) | (raw >= EVAL_TIMESTEP_LEVELS)).any())
        if bad_count or out_of_range:
            raise ValueError(
                "MLPerf FLUX evaluation timesteps must have one integer value in [0, 7] per sample."
            )
        ids = raw.to(device=like.device)
        return (ids.to(torch.float32) / float(EVAL_TIMESTEP_LEVELS)).to(dtype=self.dtype)

    # ------------------------------------------------------------------------------------------ loss
    def compute_loss(
        self, model: Any, batch: Batch, *, generator: Optional[torch.Generator] = None
    ) -> LossOutput:
        missing = [k for k in ("mean", "logvar") if k not in batch]
        if missing:
            raise ValueError(
                f"the flux_mlperf objective samples the posterior itself and needs `mean` and `logvar` in the "
                f"batch (data.source: flux_precomputed); missing {missing}"
            )
        training = bool(model.training)
        ahead = self._take_ahead(batch, generator) if self.noise_ahead and training else None
        if ahead is None:
            labels = self.sample_labels(batch["mean"], batch["logvar"], generator)
            noise = _randn_like(labels, generator)
            t = self.timesteps(batch, labels, training, generator)
        else:
            labels = self.sample_labels(batch["mean"], batch["logvar"], generator, eps=ahead.eps)
            noise, t = ahead.noise, ahead.t
        s = t.view(-1, 1, 1, 1)
        noisy = (1 - s) * labels + s * noise
        target = noise - labels
        cond = dict(batch["conditioning"])
        for key in ("encoder_hidden_states", "pooled_projections"):
            cond[key] = cond[key].to(self.dtype)
        pred = model.predict(model.pack_latents(noisy), t, cond, batch.get("guidance"))
        target = model.pack_latents(target)
        loss = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="sum") / target.numel()
        if self.noise_ahead and training and generator is not None:
            # the forward is enqueued: the copies go out before the optimizer step launches the all-gathers
            self._draw_ahead(batch, generator)
        return LossOutput(loss=loss)

    # ------------------------------------------------------------------------------------------ noise_ahead
    def _draw_ahead(self, batch: Batch, generator: torch.Generator) -> None:
        """Draw ``eps``, ``noise`` and ``t`` of the next micro-batch, assumed to have this one's shapes, and leave
        the generator where it was: the draws are a function of the generator state and the shapes only."""
        mean, logvar = batch["mean"], batch["logvar"]
        self._ahead = None
        if mean.shape != logvar.shape:  # the noise would follow the broadcast of the two: draw in place
            return
        dtype = self._labels_dtype(batch)
        state = generator.get_state()
        try:
            eps = _randn(mean.shape, self.dtype, mean.device, generator)
            noise = _randn(mean.shape, dtype, mean.device, generator)  # in place: ``_randn_like(labels)``
            t = _train_t(mean.shape[0], mean.device, self.dtype, generator)
            after = generator.get_state()
        finally:
            # a checkpoint here sees the state a key-off run holds, also when a draw raises (an allocation failure):
            # the generator is never left advanced, and nothing is stashed
            generator.set_state(state)
        self.early_drawn += 1
        self._ahead = _Ahead(state, after, tuple(mean.shape), dtype, mean.device, eps, noise, t)

    def reset_noise_ahead(self) -> None:
        """Forget the early draw and the counters. The MLPerf warm-up calls it when it is done: it runs this objective
        on a generator of its own, which the run never uses, so its last early draw would be dropped at the first real
        step and counted as stale. Values are not affected: an early draw is a function of the generator state and the
        shapes, so taking one gives the values of drawing in place, and one that does not match is dropped."""
        self._ahead = None
        self.early_drawn = self.early_taken = self.early_dropped = 0

    def noise_ahead_record(self) -> Optional[dict]:
        """What the early draws did, for ``run_summary.json``: ``early_drawn`` (made), ``early_taken`` (used by the
        next call) and ``early_dropped`` (stale: a resume, a reseed, another generator, a new shape or autocast state).
        With the key on and working ``early_taken`` is ``early_drawn - 1`` (the run's last draw is never used) and
        ``early_dropped`` is 0; the MLPerf warm-up's own draws are not counted (``reset_noise_ahead``). ``None`` with
        the key off."""
        if not self.noise_ahead:
            return None
        return {
            "early_drawn": self.early_drawn,
            "early_taken": self.early_taken,
            "early_dropped": self.early_dropped,
        }

    def _labels_dtype(self, batch: Batch) -> torch.dtype:
        """The dtype ``sample_labels`` returns now, which is the dtype of ``noise`` (``_randn_like(labels)``):
        float32 under bf16 autocast (``exp`` runs in float32 there), ``self.dtype`` without. Found on empty
        slices: no kernel, no draw."""
        mean, logvar = batch["mean"][:0], batch["logvar"][:0]
        return self.sample_labels(mean, logvar, None, eps=mean.to(self.dtype)).dtype

    def _take_ahead(self, batch: Batch, generator: Optional[torch.Generator]) -> Optional[_Ahead]:
        """The early draws, when they are exactly the draws this call would make: the generator is at the state
        they were drawn from, and the batch has the shape (and the noise the dtype) they were drawn for. Then the
        generator moves to the state after them (what drawing in place would leave). Otherwise ``None``, and the
        call draws in place."""
        ahead = self._ahead
        if ahead is None or generator is None:
            return None
        mean, logvar = batch["mean"], batch["logvar"]
        if (
            tuple(mean.shape) != ahead.shape
            or tuple(logvar.shape) != ahead.shape
            or mean.device != ahead.device
            or self._labels_dtype(batch) != ahead.dtype
            or not torch.equal(generator.get_state(), ahead.state)
        ):
            self._ahead = None  # a resume, a reseed, another generator, a new shape or autocast state: stale
            self.early_dropped += 1
            return None
        self._ahead = None
        generator.set_state(ahead.after)
        self.early_taken += 1
        return ahead


def check_objective_options() -> None:
    """Refuse the ``primus_diffusion_objective`` keys this objective would silently ignore (in any mode)."""
    stray = [k for k in IGNORED_OBJECTIVE_KEYS if options.explicit("primus_diffusion_objective." + k)]
    if stray:
        raise ValueError(
            f"primus_diffusion_objective.{', '.join(stray)} set, but the flux_mlperf objective draws t from the "
            "native uniform scheme and ignores them: remove them"
        )


def build_flux_mlperf(**_unused: Any) -> FluxMLPerfObjective:
    check_objective_options()
    return FluxMLPerfObjective(noise_ahead=noise_ahead_from_options())


register_objective("flux_mlperf", build_flux_mlperf, stages=("pretrain", "posttrain"))
