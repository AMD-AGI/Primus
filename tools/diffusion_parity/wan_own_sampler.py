###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""own-sampler lockstep: the own-sampler lockstep (hf profile ``wan_reference`` against the native Wan T2V objective, each variant drawing for itself).

The generic lockstep replays H's ``(noise, sigma)`` into every native variant. Here the native variants draw their own timestep,
noise, ``xt``, target and loss weight with the native functions (``_select_timestep``, ``_randn_like_on_cpu_then_to``,
``FlowMatchScheduler.add_noise / training_target / training_weight``). The two sides stay comparable because every step
starts from one CPU generator state ``S_s = Generator().manual_seed(seed * 100003 + s)`` (s = 1, 2, ...): H draws from a
generator set to ``S_s`` (the loop's generator is reset at step begin), the native variants run with ``torch.set_rng_state(S_s)``.

Gate D0, every step and before the first forward of H: ``timestep_H == t_N``, ``noise``, ``xt``, ``target`` and the loss
weight are ``torch.equal`` in fp32 between H and every native variant. One mismatch aborts the run (verdict FAIL-D0).

Scoring (``analyze_lockstep.py --own-sampler``): the ``loss`` of every ``step`` row is the UNWEIGHTED mean squared error (primary,
because the BSMNTW weight is 0 at grid index 0); ``step_w`` rows carry the weighted loss the optimizers actually descend,
the weight and the model timestep. Gradients are those of the weighted loss in every variant.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from diffusion_parity.trajectory import StepResult
from diffusion_parity.wan import NativeWanVariant, native_predict
from diffusion_parity.wan_trajectory import WanLockstep

D0_FIELDS = ("timestep", "noise", "xt", "target", "weight")


def step_state(seed: int, step: int) -> torch.Tensor:
    """The CPU generator state ``S_s`` of 1-based step ``step``."""
    return torch.Generator().manual_seed(int(seed) * 100003 + int(step)).get_state()


@contextlib.contextmanager
def capture_randn():
    """Record every ``torch.randn`` result made inside the block (the true fp32 CPU noise of an objective call)."""
    orig, out = torch.randn, []

    def wrapped(*a, **k):
        r = orig(*a, **k)
        out.append(r)
        return r

    torch.randn = wrapped
    try:
        yield out
    finally:
        torch.randn = orig


def _eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    a, b = a.detach().float().cpu().reshape(-1), b.detach().float().cpu().reshape(-1)
    return a.shape == b.shape and torch.equal(a, b)


def d0_mismatches(h: Dict[str, torch.Tensor], n: Dict[str, torch.Tensor]) -> List[str]:
    """Names of the D0 fields that are not bit-equal (fp32) between H's draw and a native variant's draw."""
    return [k for k in D0_FIELDS if not _eq(h[k], n[k])]


@dataclass
class NativeDraw:
    timestep: (
        torch.Tensor
    )  #: model input as native draws it (``scheduler.timesteps[id]`` fp32, on the device)
    noise: torch.Tensor
    xt: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor  #: BSMNTW ``training_weight`` (CPU scalar)

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in D0_FIELDS}


def native_scheduler():
    """The scheduler the native trainer builds for T2V (``trainers/base.py``: shift 5, sigma_min 0, extra_one_step)."""
    from primus.backends.diffusion.schedulers.flow_match import FlowMatchScheduler

    s = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    s.set_timesteps(1000, training=True)
    return s


def native_draw(scheduler, x0: torch.Tensor, state: torch.Tensor, device) -> NativeDraw:
    """One native T2V draw from CPU generator state ``state`` (global RNG, as native; restored afterwards)."""
    from primus.backends.diffusion.models.wan.train_pipeline import (
        WanFlowMatchTrainPipeline as P,
    )

    x0 = x0.float()
    saved = torch.get_rng_state()
    try:
        torch.set_rng_state(state)
        t = P._select_timestep(scheduler, device=device)
        noise = P._randn_like_on_cpu_then_to(x0, seed=None, dtype=torch.float32, device=device)
    finally:
        torch.set_rng_state(saved)
    target = scheduler.training_target(x0, noise, t)
    xt = scheduler.add_noise(x0, noise, timestep=t)
    return NativeDraw(t, noise, xt, target, scheduler.training_weight(t))


class NativeWanOwnSamplerVariant(NativeWanVariant):
    """Native variant that draws its own objective inputs (:func:`native_draw`) and trains on the native weighted loss
    (``mse_loss(mean) * training_weight``). ``StepResult.loss`` is the unweighted MSE; ``last_weighted`` the weighted one.
    """

    own_sampler = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.scheduler = native_scheduler()
        self._draw: Optional[NativeDraw] = None
        self.last_weighted = float("nan")

    def draw(self, x0: torch.Tensor, state: torch.Tensor) -> NativeDraw:
        self._draw = native_draw(self.scheduler, x0, state, self._device)
        return self._draw

    def step(self, xt, sigma, target, conditioning) -> StepResult:
        d, self._draw = self._draw, None
        if d is None:
            raise RuntimeError(f"{self.name}: step() without a draw (D0 stage did not run)")
        text = conditioning["encoder_hidden_states"]
        with self.attention_context(), self._autocast():
            pred = native_predict(self.native, d.xt, None, text, timestep=d.timestep)
            mse = torch.nn.functional.mse_loss(pred.float(), d.target.float(), reduction="mean")
            loss = mse * d.weight
        with self.attention_context():
            loss.backward()
        gn = self._clip_grad_norm()
        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.last_weighted = float(loss.detach())
        return StepResult(float(mse.detach()), gn, float(self.lr_scheduler.get_last_lr()[0]))


class OwnSamplerLockstep(WanLockstep):
    """:class:`WanLockstep` where the native variants draw for themselves and gate D0 runs inside H's draw."""

    def __init__(self, *a, own_seed: int, **kw):
        super().__init__(*a, **kw)
        self.own_seed = int(own_seed)
        self.own_variants = [x for x in self.variants if getattr(x, "own_sampler", False)]
        if len(self.own_variants) != len(self.variants):
            raise ValueError(
                "every native variant must be a NativeWanOwnSamplerVariant in the own-sampler lockstep"
            )
        self._h_pred: Optional[torch.Tensor] = None
        self._h_target: Optional[torch.Tensor] = None
        self._h_weight: Optional[torch.Tensor] = None
        self._h_timestep: Optional[torch.Tensor] = None
        self._step_no = 0
        self.d0_checks = 0

    # -------------------------------------------------------------- H side
    def on_train_begin(self, trainer) -> None:
        module = self.engine.module
        orig = module.predict

        def recording_predict(*a, **k):
            out = orig(*a, **k)
            self._h_pred = out.detach()
            return out

        module.predict = recording_predict
        super().on_train_begin(trainer)

    def detach(self) -> None:
        self.engine.module.__dict__.pop("predict", None)
        super().detach()

    def on_step_begin(self, trainer, step: int) -> None:
        self._step_no = (
            step + 1
        )  # begin events carry the 0-based step; S_s uses the 1-based step of the metrics rows
        trainer.generator.set_state(step_state(self.own_seed, self._step_no))
        self._h_pred = None
        super().on_step_begin(trainer, step)

    def _recording_noise_batch(self, batch, generator=None):
        if "seed" in batch:
            self._fail("D0: the batch carries a `seed` key, native noise would bypass the global RNG")
        with capture_randn() as cap:
            xt, sigma, target = super()._recording_noise_batch(batch, generator)
        x0 = batch["latents"]
        noise = next(t for t in cap if tuple(t.shape) == tuple(x0.shape)).to(xt.device)
        obj = self.objective
        weight = obj.weight_grid.weights_at(obj.sampler.last_index)
        h = {"timestep": sigma.float() * 1000.0, "noise": noise, "xt": xt, "target": target, "weight": weight}
        state = step_state(self.own_seed, self._step_no)
        for variant in self.own_variants:
            d = variant.draw(x0, state)
            bad = d0_mismatches(h, d.as_dict())
            self.d0_checks += 1
            self.log.write(
                {"kind": "d0", "step": self._step_no, "variant": variant.name, "ok": not bad, "mismatch": bad}
            )
            if bad:
                self._fail(f"D0 step {self._step_no}: {variant.name} differs from H in {bad}")
        self._h_target, self._h_weight, self._h_timestep = target, weight, h["timestep"]
        return xt, sigma, target

    # -------------------------------------------------------------- rows
    def on_step_end(self, trainer, step: int, metrics) -> None:
        if self._h_pred is not None and self._h_target is not None:
            mse = torch.nn.functional.mse_loss(self._h_pred.float(), self._h_target.float(), reduction="mean")
            self._h_unweighted = float(mse)
        else:
            self._fail(f"step {step}: H's prediction was not recorded")
        super().on_step_end(trainer, step, metrics)
        self._h_pred = None

    def _row(self, step, variant, loss, gn, lr, lr_used, common, dt, peak) -> None:
        by_name = {a.name: a for a in self.variants}
        if variant == self.h.name:
            weighted, loss = (
                loss,
                self._h_unweighted,
            )  # the loop reports H's weighted loss; score the unweighted one
        else:
            weighted = by_name[variant].last_weighted
        super()._row(step, variant, loss, gn, lr, lr_used, common, dt, peak)
        self.log.write(
            {
                "kind": "step_w",
                "step": step,
                "variant": variant,
                "loss_weighted": float(weighted),
                "weight": float(self._h_weight.reshape(-1)[0]),
                "timestep": float(self._h_timestep.reshape(-1)[0]),
            }
        )
