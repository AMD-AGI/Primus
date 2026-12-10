###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""DIAGNOSTIC TOOL (not part of the product package): gradient probe for comparing a tensor-parallel run with a
single-process run, or two repeats of one run.

Use ``tools/diffusion/train_with_grad_probe.py`` instead of ``primus/cli/main.py`` (``torchrun ... tools/diffusion/
train_with_grad_probe.py train pretrain --config X.yaml``): it imports this module, which declares its three options and
registers the step callback, then runs the normal CLI. The trainer, the engine and the metrics package do not import it;
the only product-side hook is the ``DiffusersEngine.grad_probe`` attribute (a callable called around the TP-replica
gradient average in ``optimizer_step``; ``None`` = off).

Set ``primus_diffusion_metrics.grad_probe_params`` (parameter names) and/or ``grad_probe_input_modules`` (module names,
e.g. ``blocks.0.ffn``) and, optionally, ``grad_probe_step`` (1-based, default 1). At that step every rank writes
``<training.output_dir>/grad_probe_rank<R>.json`` with

* per parameter: the L2 norm and the sha1 of the fp32 gradient, gathered with ``full_tensor()`` when it is a DTensor
  (a TP-sharded weight is compared whole; a TP-replicated parameter hashes this rank's copy), before and after the
  TP-replica gradient average (``pre_sync`` / ``post_sync``; see ``distributed/tp.py sync_tp_replicated_grads``);
* per mesh group (the gradients of the planned linears live on ``(dp_shard_cp, tp)``, the rest on ``dp_shard_cp``): the
  group's squared norm, and the total norm the optimizer step clips with;
* per input module: the norm and sha1 of the gradient of the module's input (for ``blocks.i.ffn`` that is the gradient
  after the column-parallel input all-reduce: it must be bit-identical on both TP peers).

``full_tensor()`` is a collective: the lists are identical on every rank, so the calls match. Off unless set; no cost
otherwise.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Dict, Optional, Tuple

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.protocols import (
    BaseStepCallback,
    register_step_callback,
)

SECTION = "primus_diffusion_metrics"
options.declare(
    SECTION,
    "grad_probe_params",  # parameter names whose step gradient (norm, sha1 of the fp32 gradient) every rank dumps
    "grad_probe_input_modules",  # module names (e.g. blocks.0.ffn) whose input gradient (norm, sha1) every rank dumps
    "grad_probe_step",  # the 1-based step the probe records (default 1)
)


def grad_probe_config() -> Optional[Tuple[Tuple[str, ...], Tuple[str, ...], int]]:
    """``(parameter names, input-gradient module names, step)`` of the gradient probe, or ``None`` when neither list is
    set. Raises on a malformed value."""
    out = []
    for name in ("grad_probe_params", "grad_probe_input_modules"):
        key = f"{SECTION}.{name}"
        raw = options.get(key)
        if raw is None:
            out.append(())
            continue
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple)) or any(not isinstance(v, str) or not v for v in raw):
            raise ValueError(f"{key} must be a list of names, got {raw!r}")
        out.append(tuple(raw))
    if not out[0] and not out[1]:
        return None
    key = f"{SECTION}.grad_probe_step"
    step = options.get(key)
    step = 1 if step is None else step
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError(f"{key} must be an integer >= 1, got {step!r}")
    return out[0], out[1], step


def install() -> None:
    """Register the probe as a step callback (call before the trainer is built; see ``train_with_grad_probe.py``)."""
    # lazy: the YAML is loaded after this runs (the launcher installs at import time), so the options are read in
    # ``on_train_begin``, not here.
    register_step_callback(GradProbeCallback(lazy=True, log=print))


def _strip(name: str) -> str:
    return name.replace("_checkpoint_wrapped_module.", "")


def _full(t: Any):
    import torch

    t = t.full_tensor() if hasattr(t, "full_tensor") else t
    return t.detach().to(torch.float32).contiguous()


def _digest(t: Any) -> Dict[str, Any]:
    f = _full(t).cpu()
    return {
        "norm": float(f.norm()),
        "sha1": hashlib.sha1(f.numpy().tobytes()).hexdigest()[:16],
        "numel": f.numel(),
    }


def param_grads(module: Any, names: Tuple[str, ...]) -> Dict[str, Any]:
    """``{name: digest}`` of the gradients of the named parameters (``None`` when a parameter has no gradient; a name that
    matches no parameter raises: a typo must not read as a pass)."""
    named = {_strip(n): p for n, p in module.named_parameters()}
    missing = [n for n in names if n not in named]
    if missing:
        raise KeyError(f"grad_probe_params names no parameter: {missing[:5]}")
    return {n: (None if named[n].grad is None else _digest(named[n].grad)) for n in names}


def group_norms(module: Any) -> Dict[str, Any]:
    """The squared norm of every mesh group of gradients and the total norm (what ``optimizer_step`` clips with)."""
    import torch

    from primus.backends.diffusion.diffusers.engine.engine import _mesh_groups

    params = [p for p in module.parameters()]
    out: Dict[str, Any] = {}
    total = 0.0
    for mesh, group in _mesh_groups(params).items():
        n = torch.nn.utils.get_total_norm([p.grad for p in group], 2.0, False, None)
        n = float(_full(n))
        key = "plain" if mesh is None else "x".join(getattr(mesh, "mesh_dim_names", None) or ("?",))
        out[key] = {"norm_sq": n * n, "params": len(group)}
        total += n * n
    out["total_norm"] = total**0.5
    return out


class GradProbeCallback(BaseStepCallback):
    def __init__(
        self,
        params: Tuple[str, ...] = (),
        input_modules: Tuple[str, ...] = (),
        step: int = 1,
        log: Optional[Callable[[str], None]] = None,
        lazy: bool = False,
    ):
        self._lazy = lazy
        self.params, self.input_modules, self.step = tuple(params), tuple(input_modules), step
        self._log = log
        self._rec: Dict[str, Any] = {}
        self._engine: Any = None
        self._out_dir: Optional[str] = None
        self._handles: list = []

    @classmethod
    def from_options(cls, **kwargs: Any) -> "GradProbeCallback":
        cfg = grad_probe_config()
        if cfg is None:
            return cls(**kwargs)
        return cls(*cfg, **kwargs)

    @property
    def enabled(self) -> bool:
        return bool(self.params or self.input_modules)

    # ---- install
    def on_train_begin(self, trainer: Any) -> None:
        if self._lazy:
            self._lazy = False
            cfg = grad_probe_config()
            if cfg is not None:
                self.params, self.input_modules, self.step = cfg
        if not self.enabled:
            return
        engine = trainer.engine
        self._engine = engine
        self._out_dir = getattr(trainer, "output_dir", None)
        if not self._out_dir:
            raise ValueError("the gradient probe writes under training.output_dir, which is not set")
        engine.grad_probe = self._on_grad
        mods = {_strip(n): m for n, m in engine.module.named_modules()}
        missing = [n for n in self.input_modules if n not in mods]
        if missing:
            raise KeyError(f"grad_probe_input_modules names no module: {missing[:5]}")
        for name in self.input_modules:
            self._handles.append(mods[name].register_forward_pre_hook(self._input_hook(name)))

    def _active(self) -> bool:
        return (
            self._engine is not None
            and self._engine.global_step + getattr(self._engine, "skipped_steps", 0) + 1 == self.step
        )

    def _input_hook(self, name: str):
        def hook(module, args):  # noqa: ARG001
            if not self._active():
                return None
            x = args[0] if args else None
            if x is not None and hasattr(x, "requires_grad") and x.requires_grad:
                x.register_hook(
                    lambda g, name=name: self._rec.setdefault("input_grads", {}).update({name: _digest(g)})
                )
            return None

        return hook

    # ---- the optimizer-step hook
    def _on_grad(self, engine: Any, stage: str) -> None:
        if not self._active():
            return
        rec = self._rec.setdefault(stage, {})
        rec["params"] = param_grads(engine.module, self.params)
        if stage == "post_sync":
            rec["groups"] = group_norms(engine.module)

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if not self.enabled or step != self.step:
            return
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self._rec["rank"], self._rec["step"] = rank, step
        os.makedirs(self._out_dir, exist_ok=True)
        path = os.path.join(self._out_dir, f"grad_probe_rank{rank}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(self._rec, f, indent=1, sort_keys=True)
        os.replace(path + ".tmp", path)
        if self._log is not None:
            self._log(f"[grad_probe] step {step}: wrote {path}")

    def on_train_end(self, trainer: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        if self._engine is not None:
            self._engine.grad_probe = None
