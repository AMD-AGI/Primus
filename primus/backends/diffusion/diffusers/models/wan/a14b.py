###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan 2.2 T2V A14B on the diffusers path: one timestep expert per run.

Wan 2.2 A14B is two 14B transformers of the Wan 2.1 architecture, split by noise level: ``transformer`` (the
high-noise expert) and ``transformer_2`` (the low-noise expert). Stock diffusers' ``WanPipeline`` switches at
``boundary_timestep = boundary_ratio * num_train_timesteps`` (``boundary_ratio`` 0.875 in the released config): a step
with ``t >= boundary_timestep`` runs ``transformer``, any other step ``transformer_2``. The timestep is
``sigma * 1000``, so the rule in sigma is ``sigma >= boundary_ratio -> high noise`` (:func:`expert_for_sigma`).

How training treats the two experts (the decision, taken from the AutoModel recipe ``recipes/diffusion/train.py``
and the diffusers pipeline; Primus's own AutoModel backend follows AutoModel):

* **One expert per run.** ``model.config.stage`` is ``high_noise`` (loads ``transformer``) or ``low_noise`` (loads
  ``transformer_2``). The other expert is never loaded: AutoModel frees it right after the pipeline is built, this
  class never reads it, so memory, FSDP2 sharding, the optimizer and the checkpoints hold one 14B model, exactly as
  for Wan 2.1 14B.
* **The run only sees its expert's noise range.** :meth:`sigma_window` is ``[boundary, 1]`` (high noise) or
  ``[0, boundary]`` (low noise) and the trainer restricts the timestep sampler to it. By default the draw is
  *truncated* (the scheme's distribution conditioned on the window); ``model.config.sigma_window_mode: clamp``
  gives the AutoModel / PAM behaviour (the loss curves only match theirs with ``clamp``). AutoModel *clamps*, which puts every out-of-window draw on the
  boundary sigma (with its default shift 3.0 and boundary 0.875, 70 % of the high-noise draws and 30 % of the
  low-noise draws).
* **Rank-identical by construction.** The expert and its window come from the configuration, which every rank reads;
  no step picks an expert from its data, so under FSDP2 every rank runs the same module in every step and no
  collective can mismatch. Training both experts in one run would need a per-step expert chosen from a shared
  generator (not the per-rank noise generator) and the sigma drawn inside that expert's window; it also doubles the
  parameter, gradient and optimizer memory. It is not offered: the two runs are independent (they share no state)
  and may run concurrently or one after the other.

Checkpoints: a run saves its expert as a bare diffusers ``WanTransformer3DModel`` directory (``final/``,
``step_N``) with the ``primus_wan.json`` sidecar recording ``stage`` and ``boundary_ratio``. A resume refuses a
checkpoint of the other expert. :func:`assemble_pipeline` combines the two expert directories into one diffusers
layout (``transformer/`` and ``transformer_2/``, ``boundary_ratio`` in ``model_index.json``) that stock
``WanPipeline.from_pretrained`` loads.

Everything else (the VAE and its 16-channel statistics, UMT5 conditioning, FSDP units, quantization filters, FLOPs,
selective AC) is the Wan 2.1 model's.
"""

from __future__ import annotations

import difflib
import json
import os
import shutil
from typing import Mapping, Optional, Tuple

from diffusers import WanTransformer3DModel

from primus.backends.diffusion.diffusers.interface import Capabilities
from primus.backends.diffusion.diffusers.models._loading import load_pretrained_strict
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.wan.model import (
    NUM_TRAIN_TIMESTEPS,
    SIDECAR,
    PrimusWanTransformer,
)
from primus.backends.diffusion.diffusers.registry import register_model

HIGH_NOISE = "high_noise"
LOW_NOISE = "low_noise"
STAGES = (HIGH_NOISE, LOW_NOISE)
#: ``truncate``: the draw is conditioned on the expert window; ``clamp``: AutoModel / PAM (out-of-window draws are put
#: on the boundary sigma)
WINDOW_MODES = ("truncate", "clamp")
#: the pipeline subfolder of each expert (stock diffusers' names)
SUBFOLDER = {HIGH_NOISE: "transformer", LOW_NOISE: "transformer_2"}
#: the ``model.config`` keys :meth:`PrimusWan22A14BTransformer.load` reads; any other key would be ignored silently
CONFIG_KEYS = ("load_from_pretrained_path", "subfolder", "stage", "boundary_ratio", "sigma_window_mode")


def check_boundary_ratio(boundary_ratio) -> float:
    """``boundary_ratio`` as a float in ``(0, 1)``; anything else leaves an expert with an empty window."""
    try:
        value = float(boundary_ratio)
    except (TypeError, ValueError):
        raise ValueError(f"boundary_ratio must be a number in (0, 1), got {boundary_ratio!r}") from None
    if not 0.0 < value < 1.0:
        raise ValueError(f"boundary_ratio must be in (0, 1), got {boundary_ratio!r}")
    return value


def expert_for_timestep(
    timestep: float, boundary_ratio: float, num_train_timesteps: int = NUM_TRAIN_TIMESTEPS
) -> str:
    """The expert diffusers' ``WanPipeline`` runs at ``timestep`` (0..1000): ``transformer`` (high noise) when
    ``timestep >= boundary_ratio * num_train_timesteps``, else ``transformer_2`` (low noise)."""
    return HIGH_NOISE if timestep >= boundary_ratio * num_train_timesteps else LOW_NOISE


def expert_for_sigma(sigma: float, boundary_ratio: float) -> str:
    """:func:`expert_for_timestep` for the contract's sigma in ``[0, 1]`` (``timestep = sigma * 1000``): the boundary
    itself belongs to the high-noise expert."""
    return HIGH_NOISE if sigma >= boundary_ratio else LOW_NOISE


@register_model(WanTransformer3DModel, name="wan2_2_a14b")
class PrimusWan22A14BTransformer(PrimusWanTransformer):
    """One expert of Wan 2.2 T2V A14B (see the module docstring). ``stage`` and ``boundary_ratio`` are runtime
    settings (set by :meth:`load` or :meth:`configure_stage`), saved in the ``primus_wan.json`` sidecar."""

    INTERFACE_VERSION = 1
    # The Wan 2.1 capabilities except the reference objective profiles: ``wan_reference`` is the Wan 2.1 recipe
    # (1000-step grid, shift 5, BSMNTW weights) and has no expert window.
    capabilities = Capabilities(
        cp=True,
        tp=True,
        pp=True,
        fp8=True,
        mx=True,
        lora=True,
        varlen=True,
        reference_objective_profiles=False,
    )
    stage: Optional[str] = None
    boundary_ratio: Optional[float] = None
    #: what a loaded ``primus_wan.json`` recorded (None: no sidecar)
    sidecar_stage: Optional[str] = None
    sidecar_boundary_ratio: Optional[float] = None
    #: how the sampler restricts its draw to :meth:`sigma_window` (``model.config.sigma_window_mode``, a sampling
    #: option, not recorded in the sidecar): ``truncate`` = conditioned on the window (default), ``clamp`` = AutoModel
    #: / PAM (draws outside the window are put on the boundary)
    window_mode: str = "truncate"

    # ---- stage ---------------------------------------------------------------------------------------
    def configure_stage(
        self, stage: str, boundary_ratio, window_mode: str = "truncate"
    ) -> "PrimusWan22A14BTransformer":
        if stage not in STAGES:
            raise ValueError(f"model.config.stage must be one of {list(STAGES)}, got {stage!r}")
        if window_mode not in WINDOW_MODES:
            raise ValueError(
                f"model.config.sigma_window_mode must be one of {list(WINDOW_MODES)}, got {window_mode!r}"
            )
        self.stage, self.boundary_ratio = stage, check_boundary_ratio(boundary_ratio)
        self.window_mode = window_mode
        return self

    def _require_stage(self) -> Tuple[str, float]:
        if self.stage is None or self.boundary_ratio is None:
            raise ValueError(
                "Wan 2.2 A14B needs model.config.stage (high_noise | low_noise) and boundary_ratio: an expert "
                "trained over the whole noise range is neither of the two"
            )
        return self.stage, self.boundary_ratio

    def sigma_window(self) -> Tuple[float, float]:
        """``(boundary, 1)`` for the high-noise expert, ``(0, boundary)`` for the low-noise one."""
        stage, boundary = self._require_stage()
        return (boundary, 1.0) if stage == HIGH_NOISE else (0.0, boundary)

    def expert_for(self, sigma: float) -> str:
        """The expert that handles ``sigma`` (the diffusers rule); this model is that expert's weights only when
        ``expert_for(sigma) == self.stage``."""
        return expert_for_sigma(sigma, self._require_stage()[1])

    # ---- checkpoint settings -------------------------------------------------------------------------
    def _sidecar_payload(self) -> dict:
        payload = super()._sidecar_payload()
        payload.update(stage=self.stage, boundary_ratio=self.boundary_ratio)
        return payload

    def _apply_sidecar(self, saved: dict) -> None:
        super()._apply_sidecar(saved)
        self.sidecar_stage = saved.get("stage")
        ratio = saved.get("boundary_ratio")
        self.sidecar_boundary_ratio = None if ratio is None else float(ratio)

    def copy_runtime_settings(self, other) -> None:
        super().copy_runtime_settings(other)
        other.stage, other.boundary_ratio = self.stage, self.boundary_ratio
        other.window_mode = self.window_mode

    def runtime_state(self) -> Mapping[str, object]:
        return {
            **super().runtime_state(),
            "wan22_stage": self.stage,
            "wan22_boundary_ratio": self.boundary_ratio,
        }

    def check_resume_state(self, saved) -> None:
        super().check_resume_state(saved)  # the fused-qkv record
        stage, boundary = self._require_stage()
        recorded = dict(saved or {})
        if "wan22_stage" not in recorded:
            raise ValueError(
                "the checkpoint has no Wan 2.2 expert record (it was not written by a wan2_2_a14b run); resuming "
                "it would train the weights of an unknown model as the "
                f"{stage} expert"
            )
        if recorded["wan22_stage"] != stage or float(recorded["wan22_boundary_ratio"]) != boundary:
            raise ValueError(
                f"the checkpoint is the {recorded['wan22_stage']} expert (boundary_ratio "
                f"{recorded['wan22_boundary_ratio']}) but this run is {stage} (boundary_ratio {boundary}): set "
                "model.config.stage / boundary_ratio to the checkpoint's, or use another output_dir"
            )

    # ---- loading -------------------------------------------------------------------------------------
    @classmethod
    def load(cls, config, torch_dtype=None) -> "PrimusWan22A14BTransformer":
        """``from_pretrained`` of the chosen expert. A checkpoint whose keys differ from the model's (missing or
        unexpected) is refused, see :func:`load_pretrained_strict`.

        ``config``: ``load_from_pretrained_path`` (a Wan 2.2 A14B diffusers pipeline directory or hub id, or a bare
        expert directory such as a previous run's ``final/``), ``stage`` (required), ``boundary_ratio`` (explicit,
        else the sidecar of a bare expert directory, else the pipeline's ``model_index.json``), ``subfolder``
        (explicit wins; by default ``transformer`` for ``high_noise`` and ``transformer_2`` for ``low_noise``; the
        stock name of the other expert is refused when ``<path>/model_index.json`` lists a ``transformer_2`` with a
        class or cannot be read, as for a hub id, and used as given when that index is readable and lists none (a
        Wan 2.1 pipeline has no such entry, a single-expert Wan 2.2 one lists it as ``[null, null]``),
        ``sigma_window_mode``. Any other key is refused. A bare stock expert folder (``.../transformer`` or
        ``.../transformer_2`` under a ``model_index.json`` that lists a ``transformer_2`` with a class, without a
        ``primus_wan.json``) is the expert its name says; a ``stage`` of the other expert is refused.
        """
        unknown = sorted(set(config) - set(CONFIG_KEYS))
        if unknown:
            hints = [
                f"{key!r}: did you mean {match[0]!r}?"
                for key in unknown
                if (match := difflib.get_close_matches(key, CONFIG_KEYS, n=1))
            ]
            raise ValueError(
                f"model.config has keys that wan2_2_a14b does not read: {unknown} (accepted: {list(CONFIG_KEYS)})"
                + (f"; {'; '.join(hints)}" if hints else "")
            )
        path = config.get("load_from_pretrained_path")
        if not path:
            raise ValueError("model.config.load_from_pretrained_path is required")
        stage = config.get("stage")
        if stage not in STAGES:
            raise ValueError(
                f"model.config.stage is required for wan2_2_a14b and must be one of {list(STAGES)}, got {stage!r}"
            )
        explicit = config.get("subfolder")
        index = os.path.join(str(path), "model_index.json")
        for other, name in SUBFOLDER.items():
            # a pipeline whose index is readable and lists no second expert has no other expert: explicit wins
            if explicit == name and other != stage and _reads_two_experts(index) is not False:
                remote = (
                    ""
                    if os.path.isdir(str(path))
                    else " The path is not a local directory, so its model_index.json cannot be read here; a "
                    "local copy of a pipeline whose index lists no second expert loads this subfolder as given."
                )
                raise ValueError(
                    f"model.config.subfolder {explicit!r} is the folder of the {other} expert in a Wan 2.2 A14B "
                    f"pipeline, but model.config.stage is {stage}: it would train the {other} weights as the "
                    f"{stage} expert. Remove subfolder (the stage picks {SUBFOLDER[stage]!r}) or set stage: "
                    f"{other}." + remote
                )
        subfolder = resolve_subfolder(path, config.get("subfolder"))
        named = None if subfolder else _stock_expert_stage(str(path))
        if named is not None and named != stage:
            raise ValueError(
                f"{path} is the stock {SUBFOLDER[named]!r} folder of a Wan 2.2 A14B pipeline, the {named} expert, "
                f"but model.config.stage is {stage}: it would train the {named} weights as the {stage} expert. "
                f"Set stage: {named}, or point load_from_pretrained_path at the pipeline directory (the stage "
                f"picks {SUBFOLDER[stage]!r})"
            )
        if subfolder == "transformer" and config.get("subfolder") is None:
            subfolder = SUBFOLDER[stage]  # a pipeline directory or hub id: the stage picks the expert
            if os.path.isdir(str(path)) and not os.path.isfile(
                os.path.join(str(path), subfolder, "config.json")
            ):
                raise ValueError(f"{path} has no {subfolder}/config.json (the {stage} expert)")
        kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
        model = load_pretrained_strict(cls, path, subfolder=subfolder, **kwargs)
        directory = os.path.join(str(path), subfolder or "")
        sidecar = os.path.join(directory, SIDECAR)
        if os.path.isfile(sidecar):  # a checkpoint saved by this path
            with open(sidecar) as f:
                model._apply_sidecar(json.load(f))
        if model.sidecar_stage is not None and model.sidecar_stage != stage:
            raise ValueError(
                f"{directory} is the {model.sidecar_stage} expert but model.config.stage is {stage}"
            )
        explicit = config.get("boundary_ratio")
        if explicit is not None:
            explicit = check_boundary_ratio(explicit)
        boundary = explicit if explicit is not None else model.sidecar_boundary_ratio
        if boundary is None:
            boundary = _pipeline_boundary_ratio(str(path))
        if boundary is None:
            raise ValueError(
                "boundary_ratio is not set: put model.config.boundary_ratio in the preset (Wan 2.2 A14B ships "
                "0.875; a hub id or a bare transformer directory has no model_index.json to read it from)"
            )
        if (
            explicit is not None
            and model.sidecar_boundary_ratio is not None
            and float(explicit) != model.sidecar_boundary_ratio
        ):
            raise ValueError(
                f"model.config.boundary_ratio {explicit} differs from the {model.sidecar_boundary_ratio} the "
                f"checkpoint in {directory} was trained with"
            )
        return model.configure_stage(stage, boundary, config.get("sigma_window_mode") or "truncate")


def _stock_expert_stage(path: str) -> Optional[str]:
    """The expert a bare expert directory holds by its name: ``transformer`` is ``high_noise`` and ``transformer_2``
    ``low_noise`` when the directory sits under a Wan 2.2 A14B pipeline's ``model_index.json`` (one that lists
    ``transformer_2``) and has no ``primus_wan.json`` (a stock folder: nothing but its name says which expert it is).
    ``None`` for any other directory, a single-expert pipeline's ``transformer`` included."""
    folder = os.path.abspath(path)
    stage = {name: stage for stage, name in SUBFOLDER.items()}.get(os.path.basename(folder))
    if stage is None or os.path.isfile(os.path.join(folder, SIDECAR)):
        return None
    return stage if _lists_two_experts(os.path.join(os.path.dirname(folder), "model_index.json")) else None


def _reads_two_experts(index: str) -> Optional[bool]:
    """What a pipeline's ``model_index.json`` says about a second expert: ``True`` when it lists ``transformer_2``
    with a class (a Wan 2.2 A14B pipeline), ``False`` when it is readable and lists none (a Wan 2.1 pipeline has no
    such entry, a single-expert Wan 2.2 one lists it as ``[null, null]``), ``None`` when it cannot be read (no
    file, as for a hub id, or not a JSON object)."""
    try:
        with open(index) as f:
            entry = json.load(f).get("transformer_2")
    except (OSError, ValueError, AttributeError):
        return None
    return isinstance(entry, (list, tuple)) and bool(entry) and entry[0] is not None


def _lists_two_experts(index: str) -> bool:
    """Whether a pipeline's ``model_index.json`` names a second expert (:func:`_reads_two_experts` is ``True``).
    ``False`` for a missing or unreadable file."""
    return _reads_two_experts(index) is True


def _pipeline_boundary_ratio(path: str) -> Optional[float]:
    """``boundary_ratio`` of a local pipeline directory's ``model_index.json``, ``None`` when there is none."""
    index = os.path.join(path, "model_index.json")
    if not os.path.isfile(index):
        return None
    with open(index) as f:
        value = json.load(f).get("boundary_ratio")
    return None if value is None else float(value)


# ---- both experts in one diffusers layout -------------------------------------------------------------
def _expert_dir(path: str, stage: str) -> str:
    path = str(path)
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise ValueError(f"{path} is not an expert directory (no config.json); pass a run's final/ directory")
    sidecar = os.path.join(path, SIDECAR)
    if os.path.isfile(sidecar):
        with open(sidecar) as f:
            recorded = json.load(f).get("stage")
        if recorded is not None and recorded != stage:
            raise ValueError(f"{path} is the {recorded} expert, not {stage}")
    return path


def assemble_pipeline(
    out_dir: str,
    *,
    high_noise: str,
    low_noise: str,
    base_pipeline: Optional[str] = None,
    boundary_ratio: Optional[float] = None,
    copy: bool = False,
) -> str:
    """Write one diffusers Wan 2.2 A14B layout from two expert directories (each a run's ``final/``).

    ``out_dir/transformer`` is the high-noise expert, ``out_dir/transformer_2`` the low-noise one, and
    ``model_index.json`` carries ``boundary_ratio`` and both entries, so stock ``WanPipeline.from_pretrained``
    reads it. ``base_pipeline`` (a local Wan 2.2 A14B pipeline directory) supplies the other components (``vae``,
    ``text_encoder``, ``tokenizer``, ``scheduler``) and its ``model_index.json``; without it the directory holds the
    two experts and a minimal ``model_index.json`` (load them with ``WanTransformer3DModel.from_pretrained(out_dir,
    subfolder=...)``). Files are symlinked unless ``copy`` is true. ``boundary_ratio`` defaults to the experts'
    recorded one (they must agree), else the base pipeline's."""
    high, low = _expert_dir(high_noise, HIGH_NOISE), _expert_dir(low_noise, LOW_NOISE)
    recorded = set()
    for d in (high, low):
        sidecar = os.path.join(d, SIDECAR)
        if os.path.isfile(sidecar):
            with open(sidecar) as f:
                ratio = json.load(f).get("boundary_ratio")
            if ratio is not None:
                recorded.add(float(ratio))
    if len(recorded) > 1:
        raise ValueError(f"the two experts were trained with different boundary ratios: {sorted(recorded)}")
    if boundary_ratio is None:
        boundary_ratio = next(iter(recorded), None)
        if boundary_ratio is None and base_pipeline:
            boundary_ratio = _pipeline_boundary_ratio(str(base_pipeline))
    if boundary_ratio is None:
        raise ValueError(
            "boundary_ratio is not recorded by the experts or the base pipeline: pass boundary_ratio"
        )
    boundary_ratio = check_boundary_ratio(boundary_ratio)
    if recorded and float(boundary_ratio) not in recorded:
        raise ValueError(f"boundary_ratio {boundary_ratio} differs from the experts' {sorted(recorded)}")
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise ValueError(f"{out_dir} exists and is not empty")
    os.makedirs(out_dir, exist_ok=True)

    def put(src: str, dst: str) -> None:
        if os.path.isdir(src):
            shutil.copytree(src, dst) if copy else os.symlink(os.path.abspath(src), dst)
        else:
            shutil.copy2(src, dst) if copy else os.symlink(os.path.abspath(src), dst)

    index = {"_class_name": "WanPipeline"}
    if base_pipeline:
        base = str(base_pipeline)
        with open(os.path.join(base, "model_index.json")) as f:
            index = json.load(f)
        for name in os.listdir(base):
            if name in ("transformer", "transformer_2", "model_index.json") or name.startswith("."):
                continue
            put(os.path.join(base, name), os.path.join(out_dir, name))
    index.setdefault("transformer", ["diffusers", "WanTransformer3DModel"])
    index["transformer_2"] = list(index["transformer"])
    index["boundary_ratio"] = boundary_ratio
    for src, sub in ((high, "transformer"), (low, "transformer_2")):
        put(src, os.path.join(out_dir, sub))
    with open(os.path.join(out_dir, "model_index.json"), "w") as f:
        json.dump(index, f, indent=2)
    return out_dir
