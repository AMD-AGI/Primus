###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The model contract of the diffusers path (``INTERFACE_VERSION = 1``).

A model class on this path subclasses a stock diffusers model and mixes in
:class:`PrimusDiffusionModel`::

    @register_model(WanTransformer3DModel, name="wan")
    class PrimusWanTransformer(PrimusDiffusionModel, WanTransformer3DModel):
        INTERFACE_VERSION = 1
        capabilities = Capabilities(cp=True, fp8=True, mx=True, lora=True)

        def predict(self, latents, timestep, conditioning, guidance=None): ...
        def fsdp_wrap_units(self): return list(self.blocks)

Everything else in Primus (trainer, engine, parallelism, quantization, export) talks to
a model only through these hooks, so adding a model never edits those packages.

The hooks never compute a loss: ``predict`` returns the raw model output, and the
objective (``protocols.Objective``) turns it into a loss. That keeps one model usable
for pretraining, preference tuning and RL.

This module must stay import-light (no torch, no diffusers at import time).
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch
    import torch.nn as nn

#: Bumped on any breaking change to the hooks below. Registered models must match it.
INTERFACE_VERSION = 1

#: The MX linear formats a model can declare in ``Capabilities.mx_formats``. Each name is also a capability request key:
#: a recipe requests the format of every MX GEMM it runs (``Precision.capability_requests``). A format that a tree has no
#: linear for is never requested there, so naming it here changes nothing in that tree.
MX_FORMATS = ("mxfp8", "mxfp6", "mxfp4")

#: Model-specific conditioning tensors (text embeddings, masks, image latents, ...), keyed
#: by the names the model's ``predict`` reads. Built by the model's conditioning adapter.
Conditioning = Mapping[str, Any]


class ConditioningAdapter:
    """Turns a raw data batch into :data:`Conditioning` (and the clean latents) for one model.

    Owned by the model: it knows which text-encoder outputs, masks, image latents and ids the
    model's ``predict`` reads. ``adapt`` returns ``(latents, conditioning)`` where ``latents`` are the
    clean model-space latents (normalized and packed as the model expects).
    """

    def adapt(self, batch: Mapping[str, Any]) -> "tuple[torch.Tensor, Conditioning]":
        raise NotImplementedError


@dataclass(frozen=True)
class Capabilities:
    """What a model supports. Config validation checks requests against this."""

    cp: bool = False  #: context (sequence) parallelism
    tp: bool = False  #: tensor parallelism
    ep: bool = False  #: expert parallelism
    #: router kinds the model's MoE layers support under ``primus_diffusion_moe.router``
    ep_routers: Tuple[str, ...] = ("expert_choice",)
    pp: bool = False  #: pipeline parallelism
    #: pipeline parallelism together with context parallelism: the stage entry of the model runs under the CP plan's hooks and
    #: keeps the carry between stages CP-local (``PpPlan.check_inputs`` refuses what the plan cannot split)
    pp_cp: bool = False
    fp8: bool = False  #: FP8 linears / attention
    mx: bool = False  #: MXFP8 / MXFP4 linears
    #: The MX formats ``mx`` covers: names from ``MX_FORMATS``, or ``None`` (default) for every MX format. A model
    #: checked for one format declares ``mx=True`` with ``mx_formats=("mxfp8",)``, and a recipe that runs another MX
    #: format is refused.
    mx_formats: Optional[Tuple[str, ...]] = None
    lora: bool = False  #: PEFT LoRA on the diffusers modules
    varlen: bool = False  #: packed variable-length batches
    reference_objective_profiles: bool = (
        False  #: ``primus_diffusion_objective.profile: wan_reference`` (Wan 2.1 T2V only)
    )

    def __post_init__(self) -> None:
        if self.mx_formats is None:
            return
        if not self.mx:
            raise ValueError(f"mx_formats={self.mx_formats!r} needs mx=True")
        unknown = [f for f in self.mx_formats if f not in MX_FORMATS]
        if unknown or not self.mx_formats:
            raise ValueError(
                f"mx_formats={self.mx_formats!r}: names must come from {MX_FORMATS} and at least one is needed "
                "(leave it None for every MX format)"
            )


def declared_mx_formats(caps: Capabilities) -> Tuple[str, ...]:
    """The MX formats ``caps`` declares: none without ``mx``, every format in ``MX_FORMATS`` when ``mx_formats`` is None."""
    if not caps.mx:
        return ()
    return MX_FORMATS if caps.mx_formats is None else tuple(f for f in MX_FORMATS if f in caps.mx_formats)


def has_capability(caps: Capabilities, name: str) -> bool:
    """Whether ``caps`` declares the request key ``name``. An MX format (a name in ``MX_FORMATS``) is declared when ``mx``
    is set and ``mx_formats`` is None or names it."""
    if name in MX_FORMATS:
        return name in declared_mx_formats(caps)
    return bool(getattr(caps, name))


#: Capability request keys: parallel degrees (``> 1`` means requested) and boolean flags. The MX format keys are flags:
#: the set of MX formats a run uses is the set of those flags that are true.
DEGREE_REQUESTS = ("cp", "tp", "ep", "pp")
FLAG_REQUESTS = ("fp8", "mx", *MX_FORMATS, "lora", "varlen")
_TRUE_TEXT = frozenset({"1", "true", "yes", "on"})
_FALSE_TEXT = frozenset({"0", "false", "no", "off", "none", "null", ""})


def as_flag(value: Any) -> bool:
    """A boolean request; ``None`` and the strings ``"false"``/``"0"``/``"off"`` are False, unknown text raises."""
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_TEXT:
            return True
        if text in _FALSE_TEXT:
            return False
        raise ValueError(f"capability request must be true or false, got {value!r}")
    return bool(value)


def as_degree(value: Any) -> int:
    """A degree request as an int; ``None``, booleans and text count as 0/1 (``"false"``/empty 0, ``"true"`` 1)."""
    if value is None:
        return 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _FALSE_TEXT:
            return 0
        if text in _TRUE_TEXT and not text.isdigit():
            return 1
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"capability degree must be an integer or true/false, got {value!r}") from None
    return int(value)


@dataclass(frozen=True)
class TpHeadPlan:
    """What head-sharded tensor parallelism needs besides the ``tp_plan()`` linears: the full head count, the
    attention modules whose ``heads`` attribute becomes the local count (``heads / tp``) and the across-heads QK norms
    (``nn.RMSNorm`` over ``heads * head_dim`` channels) that become :class:`TpAcrossHeadsRMSNorm`. Names are fully
    qualified module paths."""

    heads: int
    attention: Sequence[str]
    norms: Sequence[str] = field(default_factory=tuple)
    #: ``False`` for processors that are TP-agnostic (Qwen-Image derives ``head_dim = inner_dim // attn.heads``, so
    #: ``attn.heads`` must stay the full count); Wan's stock processor unflattens with ``attn.heads`` (``True``)
    rewrite_heads: bool = True
    #: per-head QK norms (``RMSNorm(head_dim)``, replicated weight): each TP rank sees only its heads, so the weight
    #: gradient is a *partial* sum over ``tp`` and ``sync_tp_replicated_grads`` must SUM it (not average)
    partial_grad_norms: Sequence[str] = field(default_factory=tuple)
    #: ``{linear name: block sizes}`` of row-parallel linears whose input concatenates independently column-sharded
    #: blocks (Flux single-block ``proj_out``: ``[attention | mlp]``); see ``tp_packed.py``
    packed_rowwise: Mapping[str, Sequence[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class TpSequencePlan:
    """What opt-in sequence parallelism under TP (``parallelism.tp_sequence_parallel``) needs besides ``tp_plan()``.

    ``styles`` maps fully qualified module names to ``ParallelStyle`` objects (torchtitan's ``PrepareModuleInput`` and
    ``RowwiseParallel(output_layouts=Shard(1))``, plus the model's own entry and exit hooks); an entry of the same name
    replaces the ``tp_plan()`` entry (the row-parallel linears then reduce-scatter instead of all-reduce).
    ``partial_grad_params`` are the replicated parameters whose gradient becomes a *partial* sum over ``tp`` because they
    are applied to this rank's tokens only (the per-block ``scale_shift_table`` and ``norm2`` affine): they are summed,
    not averaged, by ``sync_tp_replicated_grads``."""

    styles: Mapping[str, Any]
    partial_grad_params: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True)
class PpPlan:
    """How a model is cut into pipeline stages (a plain description; the splitting code is ``distributed/pp.py``).

    ``blocks`` names the ``nn.ModuleList`` of repeated blocks (a tuple of names for a model with several lists that run
    one after the other, e.g. Flux's double and single blocks; the cut is over their concatenation); the stage that
    owns blocks ``i..j`` keeps them in a ``nn.ModuleDict`` under their original index (the index within its own list),
    so every parameter keeps its full-model name. ``prologue`` names the
    submodules and parameters only the first stage keeps (embedders), ``epilogue`` the ones only the last stage keeps
    (output norm and projection). Everything else (parameter-free modules such as rotary tables) stays on every stage.

    ``forward(model, blocks, carry, shape, first, last)`` is the stage forward: the model's own non-block glue around
    the given ``blocks``, with the arithmetic of the stock forward. ``carry`` is the tuple the previous stage returned
    (the first stage gets ``first_args``); a non-last stage returns the tuple the next stage takes, the last stage
    returns the prediction. ``first_args(model, latents, timestep, conditioning)`` is what ``predict`` would pass to
    the stock forward, as the first stage's positional arguments. ``shape`` is the latent shape (a per-stage kwarg).

    ``stage_kwargs(model, latents, timestep, conditioning)`` (optional) returns a dict of per-micro-batch inputs that are
    not carried between stages and need no gradient (a model whose glue needs more than the latent shape on every stage, for
    example the image shapes and the text mask a rotary table is built from). Every stage computes it from its own copy of
    the micro-batch and ``forward`` receives it as extra keyword arguments. ``None`` (default): ``forward`` gets none.

    ``check_inputs(model, latents, timestep, conditioning)`` (optional) raises ``ValueError`` for a micro-batch the stage forward
    cannot run under the run's parallel layout (a model with ``Capabilities.pp_cp``: a sequence length that does not split over
    the context-parallel degree, a text mask the split cannot follow). The pipeline engine calls it on every rank for every
    micro-batch, ahead of the schedule, and raises the first message on all ranks together. An exception other than
    ``ValueError`` is agreed on in the same way: the rank it happened on re-raises it, the other ranks raise a ``ValueError``
    that says the message is on that rank. ``None`` (default): no check.
    """

    blocks: Union[str, Tuple[str, ...]]
    prologue: Sequence[str]
    epilogue: Sequence[str]
    forward: Any
    first_args: Any
    stage_kwargs: Any = None
    check_inputs: Any = None


@dataclass(frozen=True)
class QuantFilters:
    """Which ``nn.Linear`` modules a quantization swap may touch, by fully qualified name.

    A module is swapped when it matches an ``include`` glob and no ``exclude`` glob. The
    default includes everything; models exclude embeddings, norms-adjacent projections and
    the final output layer as their numerics require.
    """

    include: Sequence[str] = ("*",)
    exclude: Sequence[str] = field(default_factory=tuple)

    def matches(self, module_name: str) -> bool:
        if any(fnmatch.fnmatchcase(module_name, pat) for pat in self.exclude):
            return False
        return any(fnmatch.fnmatchcase(module_name, pat) for pat in self.include)


class PrimusDiffusionModel:
    """Mixin implemented by every model class of the diffusers path.

    Put it first in the bases so its hooks win: ``class M(PrimusDiffusionModel, DiffusersCls)``.
    ``predict`` and ``fsdp_wrap_units`` are required; the other hooks have safe defaults.
    """

    INTERFACE_VERSION: ClassVar[int] = INTERFACE_VERSION
    capabilities: ClassVar[Capabilities] = Capabilities()
    #: Whether the model's attention goes through diffusers' attention dispatch, so that
    #: ``primus_diffusion_attention.backend`` can select Primus-Turbo attention for it. A model whose attention processor
    #: calls torch SDPA directly sets False: with the backend key unset the run records ``sdpa`` for it, and an explicit
    #: ``flash`` / ``fp8`` still fails at setup (the model's ``set_attention_backend`` refuses it).
    attention_dispatch: ClassVar[bool] = True

    def predict(
        self,
        latents: "torch.Tensor",
        timestep: "torch.Tensor",
        conditioning: Conditioning,
        guidance: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        """Run the model and return its output (velocity, noise or x0 prediction). Never a loss.

        Conventions (the same for every model, so objectives and samplers need no per-model code):

        * ``timestep`` is a float tensor ``[batch]`` in ``[0, 1]`` (flow-matching sigma, 1 = pure noise).
          A model whose network wants another range (Wan: 0..1000) converts inside ``predict``.
        * ``latents`` are in the layout and normalization the model's ``pack_latents`` /
          ``normalize_latents`` produce.
        """
        raise NotImplementedError(f"{type(self).__name__}.predict is not implemented")

    # ---- latent and loading hooks (identity / stock-diffusers defaults) -------------------------
    def normalize_latents(self, latents: "torch.Tensor") -> "torch.Tensor":
        """VAE latents -> model space (Flux scale/shift, Wan per-channel mean/std). Default: identity."""
        return latents

    def denormalize_latents(self, latents: "torch.Tensor") -> "torch.Tensor":
        """Inverse of :meth:`normalize_latents`. Default: identity."""
        return latents

    def pack_latents(self, latents: "torch.Tensor") -> "torch.Tensor":
        """VAE layout -> the layout ``predict`` reads (Flux/Qwen 2x2 packing). Default: identity."""
        return latents

    def unpack_latents(self, latents: "torch.Tensor", conditioning: Conditioning) -> "torch.Tensor":
        """Inverse of :meth:`pack_latents`; ``conditioning`` carries the shapes. Default: identity."""
        return latents

    def conditioning_adapter(self) -> ConditioningAdapter:
        """The adapter building ``(latents, conditioning)`` from a data batch (required for training)."""
        raise NotImplementedError(f"{type(self).__name__}.conditioning_adapter is not implemented")

    @classmethod
    def load(
        cls, config: Mapping[str, Any], torch_dtype: Any = None, ep_slice: Optional[Tuple[int, int]] = None
    ) -> "PrimusDiffusionModel":
        """Build the model from ``model.config``. Default: ``from_pretrained`` on
        ``load_from_pretrained_path`` (a diffusers-format directory or hub id), so a checkpoint saved
        by this path loads in stock diffusers and back. A checkpoint whose keys differ from the model's (a key the
        model has and the checkpoint lacks, or the reverse) is refused with the key names, see
        :func:`~primus.backends.diffusion.diffusers.models._loading.load_pretrained_strict`; a model that has to load
        such a checkpoint overrides ``load``. Override for random init or weight conversion.

        ``ep_slice=(ep_rank, ep_size)`` is passed by the trainer under ``parallelism.ep_size > 1`` for a model that declares
        ``Capabilities.ep``: a model that can build only its slice of the experts (see the Nucleus-Image ``load``) may use it. The default
        ``load`` ignores it and returns the full model; ``apply_ep`` / ``apply_token_choice_ep`` then slice the full experts.
        """
        from primus.backends.diffusion.diffusers.models._loading import (
            load_pretrained_strict,
        )

        path = config.get("load_from_pretrained_path")
        if not path:
            raise ValueError("model.config.load_from_pretrained_path is required by the default load()")
        kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
        return load_pretrained_strict(cls, path, subfolder=config.get("subfolder"), **kwargs)

    # ---- parallelism / quantization hooks -------------------------------------------------------
    def fsdp_wrap_units(self) -> Sequence["nn.Module"]:
        """Modules to wrap individually with FSDP2/HSDP (usually the transformer blocks)."""
        raise NotImplementedError(f"{type(self).__name__}.fsdp_wrap_units is not implemented")

    def activation_checkpoint_units(self) -> Sequence["nn.Module"]:
        """Modules to checkpoint. Defaults to the FSDP wrap units."""
        return self.fsdp_wrap_units()

    def cp_plan(self) -> Optional[Mapping[str, Any]]:
        """A diffusers ``_cp_plan`` for this model, or ``None`` when it has none.

        Models with a built-in ``_cp_plan`` return it; models without one (Mochi) return
        ``None`` and are expected to use a forward-hook installer.
        """
        return getattr(self, "_cp_plan", None)

    def check_context_parallel(
        self, ulysses_degree: int, ring_degree: int = 1, autocast_dtype: Optional["torch.dtype"] = None
    ) -> None:
        """Called by the context-parallel build hook (degree > 1) before the plan is installed, with the engine's
        autocast dtype (``None`` = no autocast); raise ``ValueError`` for a run this model cannot do. Default: nothing
        to refuse."""

    def check_backward_outside_autocast(
        self, ulysses_degree: int, ring_degree: int = 1, autocast_dtype: Optional["torch.dtype"] = None
    ) -> None:
        """Called from a hook that ``DiffusersEngine.compute_log_probs`` puts on its result (context parallelism is on,
        ``autocast_dtype`` is set, and the result has a graph): it runs when the backward starts outside the engine's
        autocast; raise ``ValueError`` when this model's attention backward cannot run there. The autocast state at the
        call does not matter, only the one at the backward. The engine's own backward is inside autocast and never gets
        here. Default: nothing to refuse."""

    #: True when the attention keys are a different length from its queries under context parallelism (Nucleus-Image: the image queries
    #: meet image + text keys). diffusers' Ulysses backward only handles equal lengths; ``enable_context_parallel`` patches it on the tested
    #: diffusers series and refuses such a model on any other.
    cp_unequal_kv: ClassVar[bool] = False

    def check_cp_degrees(self, ulysses: int, ring: int) -> None:
        """Called by ``enable_context_parallel`` before CP is enabled: raise ``ContextParallelUnsupported`` for a degree mix the model
        cannot run (default: every mix is accepted)."""

    def tp_plan(self) -> Optional[Mapping[str, Any]]:
        """Tensor-parallel plan, or ``None`` (default; ``capabilities.tp`` must then be False)."""
        return None

    def tp_head_plan(self) -> Optional[TpHeadPlan]:
        """Head-sharding metadata for a ``tp_plan()`` that shards attention (default ``None``: attention replicated)."""
        return None

    def tp_sequence_plan(self) -> Optional[TpSequencePlan]:
        """Sequence parallelism under TP, or ``None`` (default: the model does not support
        ``parallelism.tp_sequence_parallel``)."""
        return None

    def pp_plan(self) -> "Optional[PpPlan]":
        """Pipeline-parallel plan, or ``None`` (default; ``capabilities.pp`` must then be False)."""
        return None

    def ep_plan(self) -> "Optional[Sequence[nn.Module]]":
        """Expert-parallel plan: the mixture-of-experts layers of the model (each exposing ``.experts``, the packed expert
        weights, and ``.gate``, the router), or ``None`` (default; ``capabilities.ep`` must then be False). The generic
        placement, dispatch and sharding code is ``distributed/ep.py``."""
        return None

    def quant_filters(self) -> QuantFilters:
        """Which linears quantization swaps may touch."""
        return QuantFilters()

    def flops_per_sample(self, latents: "torch.Tensor", conditioning: Conditioning) -> Optional[float]:
        """Model FLOPs of one training sample (forward + backward), or ``None`` when unknown (default).

        ``latents`` and ``conditioning`` are what ``predict`` receives (model space, with the batch dimension;
        only their shapes are read). Count matmul/conv/attention FLOPs as 3x the forward (backward = 2x), and
        do **not** add the forward recompute of activation checkpointing: this is *model* FLOPs, not hardware FLOPs.
        """
        return None

    def sigma_window(self) -> "Optional[tuple[float, float]]":
        """``(sigma_min, sigma_max)`` the timestep sampler must stay inside for this model, or ``None`` for the whole
        ``[0, 1]`` (default). A timestep-expert model (Wan 2.2 A14B: one expert per noise range) returns the range
        of its expert; the trainer samples sigma only inside it (truncated, not clamped)."""
        return None

    def runtime_state(self) -> Mapping[str, Any]:
        """Settings outside the weights that a checkpoint must be resumed with (default: none). Saved with every
        checkpoint; :meth:`check_resume_state` compares them on resume."""
        return {}

    def check_resume_state(self, saved: Optional[Mapping[str, Any]]) -> None:
        """Raise ``ValueError`` when ``saved`` (the ``runtime_state`` of the run that wrote the checkpoint, ``None`` for
        a checkpoint that predates the hook) does not match this model. Default: accept anything."""
        return None

    def export_splits(self) -> "Optional[Mapping[str, Sequence[tuple]]]":
        """Fused parameter name -> ``[(diffusers name, row offset, rows), ...]`` for a model whose live parameters are
        concatenations of several diffusers tensors along dim 0 (default ``None``: none). The export applies it to the
        full tensor before ``export_map`` (which stays a 1:1 rename)."""
        return None

    def export_merges(self) -> "Optional[Mapping[str, tuple]]":
        """Diffusers name -> ``(dim, [(live name, offset, size), ...])`` for a model whose diffusers tensors are
        concatenations of several live parameters along ``dim`` (the reverse of :meth:`export_splits`; default ``None``:
        none). The export gathers the live parameters and concatenates them; one part is a rename."""
        return None

    def export_map(self) -> Optional[Mapping[str, str]]:
        """Primus parameter name -> diffusers name, when they differ; ``None`` when identical.

        A model that keeps diffusers names (the default for subclasses of diffusers models)
        returns ``None``.
        """
        return None
