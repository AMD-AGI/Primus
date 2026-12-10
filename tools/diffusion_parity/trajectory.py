###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Teacher-forced lockstep trajectory runner (model-agnostic).

One process holds several *variants*. The hf variant ("H") is driven by the real ``TrainerLoop``, engine, objective and data
source. After every H step a :class:`LockstepCallback` replays H's ``(noise, sigma)`` draw from the saved generator
state (``objective.noise_batch(batch, replay_generator)``, the same function on the same state) and steps every other
variant on the same batch with that draw. Each variant runs its own forward, backward, clipping, optimizer and LR schedule.
Per step the callback logs loss, pre-clip grad norm and LR per variant, input checksums, and (at scheduled steps) the
parameter drift between variants. It aborts when any input checksum, the LR or the replayed generator state differs, when
H reports ``skipped``, or when a value is not finite.

Native-variant adapters live next to the model (``wan.py``); this module knows nothing about Wan.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import torch

from primus.backends.diffusion.diffusers.protocols import BaseStepCallback


class LockstepMismatch(RuntimeError):
    """The variants did not see identical inputs, or their LR / state diverged in a way the harness forbids."""


# ---------------------------------------------------------------------------------------------- checksums
def tensor_sha1(t: torch.Tensor, max_elems: int = 4096) -> str:
    """SHA1 of the bytes of a fixed strided slice (at most ``max_elems`` elements of the flattened tensor)."""
    flat = t.detach().reshape(-1)
    stride = max(1, flat.numel() // max_elems)
    sl = flat[::stride].contiguous()
    return hashlib.sha1(sl.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


def tensor_sum(t: torch.Tensor) -> float:
    return float(t.detach().double().sum())


def state_sum(state: Mapping[str, torch.Tensor]) -> float:
    return sum(float(v.detach().double().sum()) for v in state.values())


@torch.no_grad()
def state_equal(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> List[str]:
    """Names whose tensors differ bitwise (or are missing on one side); empty when the states are identical."""
    bad = sorted(set(a) ^ set(b))
    for k in sorted(set(a) & set(b)):
        if a[k].shape != b[k].shape or not torch.equal(a[k], b[k]):
            bad.append(k)
    return bad


# ---------------------------------------------------------------------------------------------- drift
@torch.no_grad()
def drift_stats(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    theta0: Mapping[str, torch.Tensor],
    theta0_a: Optional[Mapping[str, torch.Tensor]] = None,
    theta0_b: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """``drift = ||u_a - u_b|| / ||u_b||`` over all tensors with the updates ``u = theta - theta0`` (fp32 tensor by
    tensor, fp64 accumulation of the squared norms). ``theta0_a`` / ``theta0_b`` default to ``theta0``; a variant that
    starts elsewhere (the perturbed-rounding variant) is scored on its own update. With equal starts this is
    ``||a - b|| / ||b - theta0||``. ``per_tensor[name] = (||u_a - u_b||, ||u_b||)``."""
    num2 = den2 = ua2 = 0.0
    per: Dict[str, Tuple[float, float]] = {}
    ta, tb = theta0_a or theta0, theta0_b or theta0
    for k, bt in b.items():
        at = a[k]
        ub, ua_t = bt.float() - tb[k].float(), at.float() - ta[k].float()
        d = float((ua_t - ub).norm())
        u = float(ub.norm())
        ua = float(ua_t.norm())
        per[k] = (d, u)
        num2 += d * d
        den2 += u * u
        ua2 += ua * ua
    return {
        "drift": math.sqrt(num2) / math.sqrt(den2) if den2 > 0 else float("nan"),
        "diff_norm": math.sqrt(num2),
        "update_norm_a": math.sqrt(ua2),
        "update_norm_b": math.sqrt(den2),
        "per_tensor": per,
    }


@torch.no_grad()
def update_norm(a: Mapping[str, torch.Tensor], theta0: Mapping[str, torch.Tensor]) -> float:
    """``||a - theta0||`` over all tensors."""
    return math.sqrt(sum(float((t.float() - theta0[k].float()).norm()) ** 2 for k, t in a.items()))


def top_tensors(per_tensor: Mapping[str, Tuple[float, float]], n: int = 10) -> List[Dict[str, Any]]:
    """The ``n`` tensors with the largest ``||a - b|| / ||b - theta0||``."""
    rows = [
        {
            "name": k,
            "diff_norm": d,
            "update_norm": u,
            "ratio": d / u if u > 0 else float("inf") if d > 0 else 0.0,
        }
        for k, (d, u) in per_tensor.items()
    ]
    return sorted(rows, key=lambda r: r["ratio"], reverse=True)[:n]


def default_drift_steps(total: int) -> List[int]:
    """The logged steps: {0, 1, 2, 5, 10, 20, 30, 40, 50, then every 25 up to 200}, and always the last step."""
    steps = {0, 1, 2, 5, 10, 20, 30, 40, 50} | set(range(75, 201, 25))
    out = sorted(s for s in steps if s <= total)
    if total not in out:
        out.append(total)
    return out


# ---------------------------------------------------------------------------------------------- variants
@dataclass
class StepResult:
    loss: float  #: fp32 loss of the step
    grad_norm: float  #: pre-clip total norm
    lr: float  #: the LR after the scheduler step (what the hf loop reports as ``metrics["lr"]``)


class Variant:
    """An variant the lockstep runner steps on the shared inputs. Subclass or duck-type it."""

    name: str = "variant"
    perturbed: bool = False  #: theta0 differs from H's by design (the perturbed-rounding floor variant)

    def lr_now(self) -> float:
        """The LR the next optimizer step uses."""
        raise NotImplementedError

    def step(
        self, xt: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor, conditioning: Mapping[str, Any]
    ) -> StepResult:
        """Forward, loss, backward, clip, optimizer step, LR step, gradients set to ``None``."""
        raise NotImplementedError

    def named_state(self) -> Mapping[str, torch.Tensor]:
        """Live parameters in the common (comparison) naming; views, not copies."""
        raise NotImplementedError

    def info(self) -> Dict[str, Any]:
        return {}


class LoopVariant(Variant):
    """A read-only view of the variant the ``TrainerLoop`` drives (H): its state in the common naming."""

    def __init__(
        self,
        name: str,
        engine: Any,
        to_common: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]] = None,
    ):
        self.name = name
        self.engine = engine
        self.to_common = to_common or (lambda s: s)

    def lr_now(self) -> float:
        return float(self.engine.optimizer.param_groups[0]["lr"])

    def named_state(self) -> Mapping[str, torch.Tensor]:
        return self.to_common(dict(self.engine.module.named_parameters()))

    def info(self) -> Dict[str, Any]:
        return {"optimizer": type(self.engine.optimizer).__name__}


# ---------------------------------------------------------------------------------------------- logging
class MetricsLog:
    """Append-only ``metrics.jsonl`` (one JSON object per line, flushed per row)."""

    def __init__(self, path: Optional[str]):
        self.path = path
        self._fh = open(path, "a", buffering=1) if path else None
        self.rows: List[Dict[str, Any]] = []

    def write(self, row: Dict[str, Any]) -> None:
        self.rows.append(row)
        if self._fh:
            self._fh.write(json.dumps(row, default=repr) + "\n")

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def _reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------------------------- callback
class LockstepCallback(BaseStepCallback):
    """Steps the extra variants after every H step on the same batch and the same ``(noise, sigma)`` draw.

    ``h`` is the variant the loop drives (:class:`LoopVariant`), ``variants`` the extra ones. ``pairs`` are the ``(a, b)`` variant
    names whose drift is logged (``b`` is the reference: ``drift = ||a-b|| / ||b - theta0||``)."""

    priority = 200  # after resilience and metrics callbacks

    def __init__(
        self,
        h: Variant,
        variants: Sequence[Variant],
        engine: Any,
        objective: Any,
        log: MetricsLog,
        *,
        total_steps: int,
        pairs: Optional[Sequence[Tuple[str, str]]] = None,
        drift_steps: Optional[Iterable[int]] = None,
        require_equal_start: bool = True,
    ):
        self.h, self.variants, self.engine, self.objective, self.log = (
            h,
            list(variants),
            engine,
            objective,
            log,
        )
        self.total_steps = total_steps
        names = [h.name] + [a.name for a in self.variants]
        if len(set(names)) != len(names):
            raise ValueError(f"variant names must be unique: {names}")
        ref = self.variants[0].name if self.variants else h.name
        self.pairs = list(pairs) if pairs is not None else [(n, ref) for n in names if n != ref]
        self.drift_steps = (
            set(drift_steps) if drift_steps is not None else set(default_drift_steps(total_steps))
        )
        self.require_equal_start = require_equal_start
        self.theta0: Dict[str, torch.Tensor] = {}
        self.theta0_variant: Dict[str, Dict[str, torch.Tensor]] = (
            {}
        )  #: own theta0 of variants that start elsewhere (N~)
        self.evaluator: Optional[Callable[[Mapping[str, torch.Tensor]], float]] = None
        self.eval_steps: set = set()
        self.top: List[Dict[str, Any]] = []
        self.mismatches = 0
        self._loop = None
        self._state_at_begin: Optional[torch.Tensor] = None
        self._h_draw: Optional[Dict[str, Any]] = None
        self._lr_used_h = float("nan")
        self._t_begin = 0.0
        # the unwrapped noise_batch: the replay must not be recorded as H's draw
        self._noise_batch = objective.noise_batch
        objective.noise_batch = self._recording_noise_batch  # instance attribute shadows the method

    # -------------------------------------------------------------- wiring
    def attach(self, loop: Any) -> "LockstepCallback":
        if loop.grad_accum != 1:
            raise ValueError("the lockstep harness needs gradient_accumulation_steps == 1")
        self._loop = loop
        loop.ext.add_step_callback(self)
        return self

    def detach(self) -> None:
        """Remove the callback and restore the objective (the default ``extension_points`` outlive a run)."""
        if self._loop is not None and self in self._loop.ext.step_callbacks:
            self._loop.ext.step_callbacks.remove(self)
        self.objective.__dict__.pop("noise_batch", None)

    def _recording_noise_batch(self, batch, generator=None):
        xt, sigma, target = self._noise_batch(batch, generator)
        if self._h_draw is not None:
            raise LockstepMismatch("H drew noise more than once in a step (gradient accumulation?)")
        self._h_draw = {
            "xt_sha1": tensor_sha1(xt),
            "target_sha1": tensor_sha1(target),
            "sigma": sigma.float().tolist(),
        }
        return xt, sigma, target

    def _fail(self, msg: str) -> None:
        self.mismatches += 1
        self.log.write({"kind": "abort", "reason": msg})
        raise LockstepMismatch(msg)

    # -------------------------------------------------------------- events
    def on_train_begin(self, trainer) -> None:
        h_state = self.h.named_state()
        self.theta0 = {k: v.detach().clone() for k, v in h_state.items()}
        for variant in self.variants:
            if getattr(variant, "perturbed", False):  # starts from a perturbed theta0 by design
                self.theta0_variant[variant.name] = {
                    k: v.detach().clone() for k, v in variant.named_state().items()
                }
                continue
            bad = state_equal(self.theta0, variant.named_state())
            if bad and self.require_equal_start:
                self._fail(
                    f"theta0 of {variant.name} differs from {self.h.name} (bitwise) in {len(bad)} tensors, e.g. {bad[:3]}"
                )
        for variant in [self.h] + self.variants:
            self.log.write(
                {
                    "kind": "start",
                    "variant": variant.name,
                    "param_sum": state_sum(variant.named_state()),
                    "lr_now": variant.lr_now(),
                    **variant.info(),
                }
            )
        self._eval(0)

    def on_step_begin(self, trainer, step: int) -> None:
        self._state_at_begin = trainer.generator.get_state().clone()
        self._h_draw = None
        self._lr_used_h = self.h.lr_now()
        _reset_peak()
        _sync()
        self._t_begin = time.perf_counter()

    def on_step_end(self, trainer, step: int, metrics: Mapping[str, float]) -> None:
        _sync()
        h_time = time.perf_counter() - self._t_begin
        h_peak = _peak_gb()
        if metrics.get("skipped"):
            self._fail(f"step {step}: H reported a skipped step; the variants would desynchronize")
        if not trainer.step_batches or self._h_draw is None:
            self._fail(f"step {step}: no batch or no noise draw recorded for H")
        batch = trainer.step_batches[0]
        h_loss, h_gn, h_lr = float(metrics["loss"]), float(metrics["grad_norm"]), float(metrics["lr"])
        sample = list(batch.get("video_paths") or batch.get("prompts") or [])
        self.engine.optimizer_zero_grad()  # the loop does it at the next step's start; free the gradients now

        # replay H's draw: same function, same generator state
        from primus.backends.diffusion.diffusers.engine.engine import _to_device

        replay = torch.Generator().manual_seed(0)
        replay.set_state(self._state_at_begin)
        bd = _to_device(batch, self.engine.config.device, self.engine._dtype())
        x0 = bd["latents"]
        noise_probe = torch.Generator().manual_seed(0)
        noise_probe.set_state(self._state_at_begin)
        noise = torch.randn(
            x0.shape, generator=noise_probe, device="cpu", dtype=torch.float32
        )  # the first draw of noise_batch
        xt, sigma, target = self._noise_batch(bd, replay)
        if not torch.equal(replay.get_state(), trainer.generator.get_state()):
            self._fail(f"step {step}: the replayed generator state differs from H's after its draw")
        cond = bd["conditioning"]
        ref = {
            "xt_sha1": tensor_sha1(xt),
            "target_sha1": tensor_sha1(target),
            "sigma": sigma.float().tolist(),
        }
        if ref != self._h_draw:
            self._fail(f"step {step}: replayed inputs differ from H's (H {self._h_draw}, replay {ref})")
        common = {
            "noise_sum": tensor_sum(noise),
            "noise_sha1": tensor_sha1(noise),
            "xt_sha1": ref["xt_sha1"],
            "target_sha1": ref["target_sha1"],
            "cond_sha1": (
                tensor_sha1(cond["encoder_hidden_states"]) if "encoder_hidden_states" in cond else None
            ),
            "sigma": ref["sigma"][0] if len(ref["sigma"]) == 1 else ref["sigma"],
            "sample_id": sample,
        }
        self._row(step, self.h.name, h_loss, h_gn, h_lr, self._lr_used_h, common, h_time, h_peak)

        for variant in self.variants:
            pre = (tensor_sha1(xt), tensor_sha1(target), sigma.float().tolist())
            if pre != (ref["xt_sha1"], ref["target_sha1"], ref["sigma"]):
                self._fail(f"step {step}: the inputs of {variant.name} differ from H's")
            lr_used = variant.lr_now()
            _reset_peak()
            _sync()
            t0 = time.perf_counter()
            res = variant.step(xt, sigma, target, cond)
            _sync()
            dt, peak = time.perf_counter() - t0, _peak_gb()
            if (tensor_sha1(xt), tensor_sha1(target), sigma.float().tolist()) != pre:
                self._fail(f"step {step}: {variant.name} modified the shared inputs")
            if lr_used != self._lr_used_h or res.lr != h_lr:
                self._fail(
                    f"step {step}: LR differs: H used {self._lr_used_h} -> {h_lr}, {variant.name} used {lr_used} -> {res.lr}"
                )
            self._row(step, variant.name, res.loss, res.grad_norm, res.lr, lr_used, common, dt, peak)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if step in self.drift_steps:
            self._drift(step)
        self._eval(step)

    def _eval(self, step: int) -> None:
        """Loss on the fixed eval batch of every variant's parameters, all through the same forward code (the evaluator)."""
        if self.evaluator is None or step not in self.eval_steps:
            return
        for variant in [self.h] + self.variants:
            _sync()
            self.log.write(
                {
                    "kind": "eval",
                    "step": step,
                    "variant": variant.name,
                    "loss": float(self.evaluator(variant.named_state())),
                }
            )

    def on_train_end(self, trainer) -> None:
        self.log.close()

    # -------------------------------------------------------------- rows
    def _row(self, step, variant, loss, gn, lr, lr_used, common, dt, peak) -> None:
        if not (math.isfinite(loss) and math.isfinite(gn)):
            self._fail(f"step {step}: {variant} has a non-finite loss ({loss}) or grad norm ({gn})")
        self.log.write(
            {
                "kind": "step",
                "step": step,
                "variant": variant,
                "loss": float(loss),
                "grad_norm": float(gn),
                "lr": lr,
                "lr_used": lr_used,
                **common,
                "step_time_s": dt,
                "peak_mem_gb": peak,
            }
        )

    def _drift(self, step: int) -> None:
        states = {a.name: a.named_state() for a in [self.h] + self.variants}
        for name, st in states.items():
            self.log.write(
                {
                    "kind": "param",
                    "step": step,
                    "variant": name,
                    "param_sum": state_sum(st),
                    "update_norm": update_norm(st, self.theta0_variant.get(name, self.theta0)),
                }
            )
        for a, b in self.pairs:
            stats = drift_stats(
                states[a], states[b], self.theta0, self.theta0_variant.get(a), self.theta0_variant.get(b)
            )
            per = stats.pop("per_tensor")
            self.log.write({"kind": "drift", "step": step, "a": a, "b": b, **stats})
            if step == self.total_steps and a == self.h.name and not self.top:
                self.top = top_tensors(per)
                self.log.write({"kind": "top_tensors", "step": step, "a": a, "b": b, "tensors": self.top})


# ---------------------------------------------------------------------------------------------- data wrapper
class PreviewSource:
    """Wraps the loop's data source: ``on_first(batch)`` sees the first batch before step 1 (the T0 forward check),
    and ``transform`` (the ``--crop-frames`` diagnostic) maps every batch. Iteration is delegated to the source.
    """

    def __init__(
        self,
        source: Any,
        on_first: Optional[Callable[[Any], None]] = None,
        transform: Optional[Callable[[Any], Any]] = None,
    ):
        self.source, self.on_first, self.transform = source, on_first, transform

    def __iter__(self):
        for i, batch in enumerate(iter(self.source)):
            if self.transform is not None:
                batch = self.transform(batch)
            if i == 0 and self.on_first is not None:
                self.on_first(batch)
            yield batch

    def state_dict(self):
        return self.source.state_dict()

    def load_state_dict(self, state):
        self.source.load_state_dict(state)
