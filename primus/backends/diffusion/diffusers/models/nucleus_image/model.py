###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Nucleus-Image (the diffusers MoE class) on the diffusers path, the model of expert parallelism (``distributed/ep.py``).

A subclass of ``NucleusMoEImageTransformer2DModel`` with the Primus hooks; the diffusers forward is untouched. ``predict``
takes the contract's ``timestep`` in ``[0, 1]``, which is what the diffusers Nucleus pipeline feeds the transformer (the
timestep embedder scales by 1000 itself). Latents are packed 2x2 into tokens as the pipeline does; the adapter is
Qwen-Image's (same VAE layout) with the flat ``img_shapes`` the Nucleus pipeline uses.

**Random init and expert init.** ``load`` builds a reduced model from ``model.config.arch`` (constructor overrides) with a
required ``seed`` (every rank draws the same weights), or loads a diffusers-format checkpoint. diffusers creates the packed
expert weights (``SwiGLUExperts.gate_up_proj`` / ``down_proj``) with ``torch.empty`` and never initialises them, so a random
init model would hold garbage that differs per rank; ``init_experts`` draws them from ``N(0, 0.02)``, one generator per global
expert seeded by ``(seed, layer, weight, expert index)``, so the values do not depend on the expert-parallel degree.

**Local experts.** ``load(config, torch_dtype, ep_slice=(ep_rank, ep_size))`` (the trainer passes it under ``ep_size > 1``)
builds the packed experts with only the local ``[E/ep, ...]`` rows (``local_experts``: meta construction, then real empty
tensors); the checkpoint path reads only those rows of a local safetensors directory. ``distributed/ep.py`` documents the rest.

No weights, no licence question: the reduced configs here are random-init. ``flops_per_sample`` is not defined.
"""

from __future__ import annotations

import contextlib
import glob
import json
import logging
import math
import os
import threading
import weakref
from collections import OrderedDict

import torch
from diffusers import NucleusMoEImageTransformer2DModel
from diffusers.models.transformers.transformer_nucleusmoe_image import (
    NucleusMoELayer,
    SwiGLUExperts,
)
from torch import nn

from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
    TokenChoiceExperts,
    TokenChoiceMoE,
)
from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PpPlan,
    PrimusDiffusionModel,
)
from primus.backends.diffusion.diffusers.models._loading import load_pretrained_strict
from primus.backends.diffusion.diffusers.models._subfolder import resolve_subfolder
from primus.backends.diffusion.diffusers.models.qwen_image.conditioning import (
    QwenImageConditioningAdapter,
)
from primus.backends.diffusion.diffusers.registry import register_model

EXPERT_INIT_STD = 0.02
#: std of the router weight of a token-choice model at random init (``TokenChoiceGate``'s own); see ``init_router``
ROUTER_INIT_STD = 0.02
#: marker written next to an export of a token-choice model (see ``token_choice_marker``)
TC_MARKER = "primus_nucleus_token_choice.json"
EXPERT_WEIGHTS = ("gate_up_proj", "down_proj")


@contextlib.contextmanager
def local_experts(ep_rank: int, ep_size: int):
    """Inside the context every ``SwiGLUExperts`` is built with only the experts ``[r*E/ep, (r+1)*E/ep)`` (parameters
    ``[E/ep, ...]``, uninitialised; ``num_experts`` stays the global count). The stock constructor runs on the meta device, so
    no full-size tensor is ever allocated; it draws no random numbers (``torch.empty``), so the dense parameters see the same
    RNG stream as in a full build."""
    original = SwiGLUExperts.__init__

    def init(self, *args, **kwargs):
        with torch.device("meta"):
            original(self, *args, **kwargs)
        if self.num_experts % ep_size:
            raise ValueError(
                f"num_experts {self.num_experts} is not divisible by parallelism.ep_size {ep_size}"
            )
        for name in EXPERT_WEIGHTS:
            full = getattr(self, name)
            shape = (self.num_experts // ep_size,) + tuple(full.shape[1:])
            self.register_parameter(name, nn.Parameter(torch.empty(shape, dtype=full.dtype)))
        self._local_slice = (ep_rank, ep_size)

    SwiGLUExperts.__init__ = init
    try:
        yield
    finally:
        SwiGLUExperts.__init__ = original


def _checkpoint_files(directory: str):
    """``{tensor key: safetensors file}`` of a local diffusers directory, or ``None`` when it holds no safetensors."""
    index = os.path.join(directory, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return {k: os.path.join(directory, v) for k, v in json.load(f)["weight_map"].items()}
    files = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
    if not files:
        return None
    from safetensors import safe_open

    table = {}
    for path in files:
        with safe_open(path, framework="pt") as f:
            table.update({k: path for k in f.keys()})
    return table


def _read_marker(directory: str):
    """The token-choice marker of an export directory, or ``None``. Refused when the YAML router is not token-choice (the model would
    otherwise run token-choice routing with the expert-choice machinery)."""
    path = os.path.join(directory, TC_MARKER)
    if not os.path.isfile(path):
        return None
    from primus.backends.diffusion.diffusers.distributed.ep import EpConfig

    if EpConfig.from_options().router != "token_choice":
        raise ValueError(
            f"{directory!r} is a token-choice export ({TC_MARKER}): set primus_diffusion_moe.router: token_choice to load it "
            "(stock Nucleus-Image loading would drop the router bias buffers and re-initialise a missing shared expert)"
        )
    with open(path) as f:
        return json.load(f)


def _check_marker_settings(model, marker, directory: str) -> None:
    """The swapped model must have the settings the export was written with (sigmoid / renormalisation / route scale are the preset's)."""
    have = model.token_choice_marker()
    for key in ("score_func", "norm_topk_prob", "route_scale"):
        if marker.get(key) is not None and marker[key] != have[key]:
            raise ValueError(
                f"token-choice export {directory!r} was written with {key} {marker[key]!r}, this build swaps with {have[key]!r}"
            )


def _load_bias(model, directory: str, files) -> None:
    """Copy the ``e_score_correction_bias`` buffers of a token-choice export into the swapped ``model`` (``from_pretrained`` dropped them)."""
    from safetensors import safe_open

    wanted = {n: b for n, b in model.named_buffers() if n.endswith("e_score_correction_bias")}
    missing = sorted(set(wanted) - set(files))
    if missing:
        raise ValueError(f"token-choice export {directory!r} lacks the bias buffers {missing[:3]}")
    with torch.no_grad():
        for name, buf in wanted.items():
            with safe_open(files[name], framework="pt") as handle:
                buf.copy_(handle.get_tensor(name))


def _read_rows(handle, key: str, lo: int, hi: int) -> torch.Tensor:
    """Rows ``[lo, hi)`` of a tensor in a safetensors file (only those bytes are read)."""
    return handle.get_slice(key)[lo:hi]


def load_local_checkpoint(model, directory: str, ep_slice, files) -> None:
    """Copy a diffusers safetensors checkpoint into ``model`` (built with ``local_experts``): full tensors for the dense
    parameters, rows ``[rank*E/ep, (rank+1)*E/ep)`` of the packed expert tensors. Strict on keys and shapes.
    """
    from safetensors import safe_open

    rank, size = ep_slice
    state = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    persistent = set(model.state_dict().keys())
    expert_keys = {
        f"{name}.{w}": mod
        for name, mod in model.named_modules()
        if isinstance(mod, (SwiGLUExperts, TokenChoiceExperts))
        for w in EXPERT_WEIGHTS
    }
    missing = sorted(persistent - set(files))
    unexpected = sorted(set(files) - persistent)
    if missing or unexpected:
        raise ValueError(
            f"checkpoint {directory!r} does not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}"
        )
    handles = {}
    try:
        with torch.no_grad():
            for key, path in sorted(files.items()):
                if path not in handles:
                    handles[path] = safe_open(path, framework="pt")
                handle = handles[path]
                target = state[key]
                if key in expert_keys:
                    local = target.shape[0]
                    tensor = _read_rows(handle, key, rank * local, (rank + 1) * local)
                else:
                    tensor = handle.get_tensor(key)
                if tuple(tensor.shape) != tuple(target.shape):
                    raise ValueError(
                        f"checkpoint tensor {key} has shape {tuple(tensor.shape)}, the model wants {tuple(target.shape)}"
                    )
                target.copy_(tensor)
    finally:
        handles.clear()


class NucleusConditioningAdapter(QwenImageConditioningAdapter):
    """Qwen-Image's adapter with the flat ``img_shapes`` ``[(F, H/2, W/2)] * B`` of the Nucleus pipeline (F = 1 for an image;
    a video latent ``[B, C, F, H, W]`` keeps its F frames, see ``PrimusNucleusMoEImageTransformer.pack_latents``).
    """

    allow_frames = True

    def adapt(self, batch):
        latents, cond = super().adapt(batch)
        cond["img_shapes"] = [shape[0] for shape in cond["img_shapes"]]
        return latents, cond


def _active_experts_per_token(layer) -> float:
    """Routed experts one token runs through: ``top_k`` of a layer that carries a token-choice router config (``cfg``
    on the layer or on its gate), else the capacity factor of an expert-choice layer (the average number of experts
    that pick a token). The router config comes first: a layer swapped to token choice keeps the stock layer's
    ``capacity_factor`` attribute, which says nothing about how it routes."""
    cfg = getattr(layer, "cfg", None) or getattr(getattr(layer, "gate", None), "cfg", None)
    for value in (
        getattr(cfg, "top_k", None),
        getattr(layer, "top_k", None),
        getattr(layer, "capacity_factor", None),
    ):
        if value:
            return float(value)
    return 1.0


#: the rotary tables of a ``pos_embed`` module, per (image shapes, text length, device), oldest first: ``(tables, ready event,
#: producing stream)`` (``_rotary_for``; the event and the stream are ``None`` off an accelerator)
_ROTARY_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_ROTARY_LOCK = threading.Lock()
#: a run has one latent shape and a few text lengths; the bound keeps a bucketed run from growing the cache without end
_ROTARY_ENTRIES = 8


def _hashable(value):
    return tuple(_hashable(v) for v in value) if isinstance(value, (list, tuple)) else value


def _tensors(value):
    """The tensors in ``value``, a tensor or a (nested) tuple or list of them."""
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _tensors(v)


def _cuda_for(device):
    """``torch.cuda`` for a CUDA (or ROCm) device, else ``None``: the streams and events only exist there (a seam for the CPU test)."""
    return torch.cuda if device.type == "cuda" else None


def _rotary_for(pos_embed, img_shapes, text_seq_len, device):
    """``pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=device)``, computed once per distinct (image shapes, text
    length, device) and returned as it is afterwards.

    The diffusers rotary module makes two int64 scalars from Python numbers with ``torch.tensor(..., device=device)`` and uploads its
    position table on every call. Each scalar is a blocking host-to-device copy that waits for everything queued on the compute
    stream, and a pipeline stage calls the module at the start of every micro-batch forward: under the threaded DualPipeV overlap
    the forward thread then waits for the backward thread's queued kernels, twice per forward, before it can issue its own. The
    tables are constants of those three inputs (the module has no parameter, the tables carry no gradient), so a repeat call returns
    the first call's tensors, bit for bit. Shapes that cannot be hashed take the uncached call.

    The returned tensors are shared by every caller, the threads of the overlap and both stages of a rank included: read them, never
    modify them in place. On an accelerator a caller on another stream than the one that built them is ordered after the build (the
    caller's stream waits on an event recorded at the build; the host does not block) and tells the caching allocator it uses them
    (``record_stream``), so a dropped cache entry cannot give their memory to a kernel queued ahead of that stream's reads.
    """
    try:
        key = (_hashable(img_shapes), int(text_seq_len), str(device))
        hash(key)
    except TypeError:
        return pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=device)
    cuda = _cuda_for(device)
    with _ROTARY_LOCK:
        entries = _ROTARY_CACHE.setdefault(pos_embed, OrderedDict())
        hit = entries.get(key)
    if hit is not None:
        tables, ready, producer = hit
        if cuda is not None:
            current = cuda.current_stream(device)
            current.wait_event(ready)
            if current != producer:
                for tensor in _tensors(tables):
                    tensor.record_stream(current)
        return tables
    tables = pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=device)
    ready = producer = None
    if cuda is not None:
        producer = cuda.current_stream(device)
        ready = cuda.Event()
        ready.record(producer)
    with _ROTARY_LOCK:
        entries[key] = (tables, ready, producer)
        while len(entries) > _ROTARY_ENTRIES:
            entries.popitem(last=False)
    return tables


_NO_LENGTH_WARNED: list = []


def _synthetic_tokens():
    """``(image tokens, text tokens)`` of one sample of the synthetic source in the options, ``(None, None)`` without one."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.data.synthetic import SyntheticConfig

    raw = options.get("primus_diffusion_data.synthetic")
    if raw is None:
        return None, None
    cfg = SyntheticConfig.from_mapping(raw)
    return cfg.tokens_per_sample(), cfg.text_len


def nucleus_stage_forward(
    model, blocks, carry, shape, first, last, *, img_shapes, encoder_hidden_states_mask=None
):
    """One pipeline stage of ``NucleusMoEImageTransformer2DModel.forward`` (``distributed/pp.py`` installs it).

    The model's own non-block glue, in the stock order and with the stock arithmetic, around the ``blocks`` this stage owns:
    the first stage runs the prologue (``img_in``, ``txt_norm``, the timestep embedding), every stage gets the rotary table (built
    once per shape, ``_rotary_for``) and rebuilds the joint attention mask locally, the last stage runs the epilogue (``norm_out``,
    ``proj_out``). The block, attention and router code is not copied; the glue is adapted from diffusers (the stock forward,
    diffusers 0.43). ``carry`` is ``(latents, timestep, text)`` for the first stage and the previous stage's
    ``(hidden_states, encoder_hidden_states, temb)`` otherwise (``encoder_hidden_states`` is the normalised text, which a block
    reads but does not update, and the MoE gate reads ``temb``); a non-last stage returns that 3-tuple, the last stage the
    prediction. ``img_shapes`` and the text mask arrive as the plan's ``stage_kwargs`` (they are the micro-batch's conditioning,
    not carried; the packed ``shape`` does not give the image height and width). The stage-glue test compares the composed stages
    with the stock forward bit for bit, so a diffusers change to the glue fails there.
    """
    # a private diffusers helper: imported here so that a diffusers release without it fails this stage glue, not the import
    # of every model in this file
    from diffusers.models.transformers.transformer_nucleusmoe_image import (
        _compute_text_seq_len_from_mask,
    )

    if first:
        hidden_states, timestep, encoder_hidden_states = carry
        hidden_states = model.img_in(hidden_states)
        timestep = timestep.to(hidden_states.dtype)
        encoder_hidden_states = model.txt_norm(encoder_hidden_states)
        temb = model.time_text_embed(timestep, hidden_states)
    else:
        hidden_states, encoder_hidden_states, temb = carry
    text_seq_len, _, encoder_hidden_states_mask = _compute_text_seq_len_from_mask(
        encoder_hidden_states, encoder_hidden_states_mask
    )
    image_rotary_emb = _rotary_for(model.pos_embed, img_shapes, text_seq_len, hidden_states.device)
    block_attention_kwargs = {}
    if encoder_hidden_states_mask is not None:
        batch_size, image_seq_len = hidden_states.shape[:2]
        image_mask = torch.ones((batch_size, image_seq_len), dtype=torch.bool, device=hidden_states.device)
        block_attention_kwargs["attention_mask"] = torch.cat([image_mask, encoder_hidden_states_mask], dim=1)
    for block in blocks:
        hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            attention_kwargs=block_attention_kwargs,
        )
    if not last:
        return hidden_states, encoder_hidden_states, temb
    hidden_states = model.norm_out(hidden_states, temb)
    return model.proj_out(hidden_states)


def nucleus_cp_carry_meta(model, img_shapes, text_len, cp, dtype):
    """The ``(shape, dtype)`` signature of the carry one rank of a ``cp``-way Ulysses group holds between two blocks:
    ``(hidden_states, encoder_hidden_states, temb)``, one ``((*shape), dtype)`` per tensor, so a pipeline stage can state its static
    metadata from the config without running a prologue. Test-only groundwork: nothing under ``primus/`` calls it yet.

    A rank holds ``B x S/cp x inner_dim`` image tokens between two blocks. The text travels at its **full** length,
    ``B x T x joint_attention_dim`` (the normalised text, which a block reads and does not update): the cp plan splits it again
    at the entry of every block (diffusers passes the same text to each block), so a block computes on ``T/cp`` text tokens
    but the stage boundary carries all ``T``, and the stage glue builds the rotary table from the carried length. ``temb`` is per
    sample and is **not** split (``B x inner_dim``). ``S`` is the full clip, ``F x H/2 x W/2`` of ``img_shapes`` (a list with one
    ``(F, H/2, W/2)`` per sample); ``cp == 1`` is the unsplit carry. A pre-hook on any block after the first sees these shapes
    (tested); inside the block the text is ``T/cp``. Raises ``ValueError`` when ``S`` or ``text_len`` does not divide by ``cp``
    (the model's own check, ``require_even_split``, is the same rule).
    """
    if cp < 1:
        raise ValueError(f"cp must be >= 1, got {cp}")
    if not img_shapes:
        raise ValueError("img_shapes must list one (F, H/2, W/2) per sample")
    first = tuple(img_shapes[0])
    frames, h2, w2 = first
    tokens = int(frames) * int(h2) * int(w2)
    bad = {n: v for n, v in (("image_tokens", tokens), ("text_tokens", int(text_len))) if v % cp}
    if bad:
        raise ValueError(
            "context parallelism splits the sequence axes evenly over %d ranks, but %s is not divisible by %d"
            % (cp, ", ".join(f"{n}={v}" for n, v in bad.items()), cp)
        )
    cfg = model.config
    batch = len(img_shapes)
    inner = int(cfg.num_attention_heads) * int(cfg.attention_head_dim)
    return (
        ((batch, tokens // cp, inner), dtype),
        ((batch, int(text_len), int(cfg.joint_attention_dim)), dtype),
        ((batch, inner), dtype),
    )


def nucleus_pp_check_inputs(model, latents, timestep, conditioning):
    """``PpPlan.check_inputs``: the refusals ``predict`` makes under context parallelism (a text mask, a clip or text length that does not
    divide by the CP degree), for a pipeline stage, whose entry never calls ``predict``. A no-op without context parallelism.
    """
    model._check_cp_inputs(latents, conditioning)


def nucleus_first_args(model, latents, timestep, conditioning):
    """The first stage's positional arguments: what ``PrimusNucleusMoEImageTransformer.predict`` passes to the stock forward."""
    return (latents, timestep, conditioning["encoder_hidden_states"])


def nucleus_stage_kwargs(model, latents, timestep, conditioning):
    """What every stage needs from its own copy of the micro-batch: the image shapes (rotary table) and the text mask."""
    return {
        "img_shapes": conditioning["img_shapes"],
        "encoder_hidden_states_mask": conditioning.get("encoder_hidden_states_mask"),
    }


@register_model(NucleusMoEImageTransformer2DModel, name="nucleus_moe")
class PrimusNucleusMoEImageTransformer(PrimusDiffusionModel, NucleusMoEImageTransformer2DModel):
    INTERFACE_VERSION = 1
    # cp: Ulysses only (see :meth:`cp_plan`); ring, a text mask and a length that does not divide are refused (:meth:`_check_cp_inputs`)
    capabilities = Capabilities(
        cp=True, ep=True, pp=True, pp_cp=True, ep_routers=("expert_choice", "token_choice")
    )
    # No ``primus_diffusion_validation.decode`` family: the packed latents are Qwen-Image's (the ``flux`` and ``wan`` decodes
    # read another VAE and layout), and this path wires no decode for them. A ``decode`` request is refused at the start of
    # the run (``ValidationSampler._check_decode``), not at the first sample.
    validation_decode_families = ()
    #: the packed expert weights are drawn from ``N(0, expert_init_std)`` per global expert (``meta_build.init_experts``)
    expert_init_std = EXPERT_INIT_STD
    expert_weight_names = EXPERT_WEIGHTS
    cp_unequal_kv = True  # the image queries meet image + text keys: see ``attention.cp.fix_ulysses_backward_for_unequal_kv``

    def predict(self, latents, timestep, conditioning, guidance=None):
        """``latents`` packed ``[B, N, 4*C]``; ``timestep`` ``[B]`` in [0, 1]; ``conditioning`` from the adapter."""
        if getattr(self, "pp_stage", None) is not None:
            raise RuntimeError(
                "this rank holds pipeline stage %d of %d: the model cannot predict on its own (use the pipeline engine)"
                % self.pp_stage
            )
        # the chunks of a virtual rank (two per rank, or a slice run)
        if getattr(self, "pp_stages", None) is not None:
            raise RuntimeError(
                "this rank holds pipeline stages %s: the model cannot predict on its own (use the pipeline engine)"
                % (tuple(self.pp_stages),)
            )
        self._check_cp_inputs(latents, conditioning)
        return self(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=conditioning["encoder_hidden_states"],
            encoder_hidden_states_mask=conditioning.get("encoder_hidden_states_mask"),
            img_shapes=conditioning["img_shapes"],
            return_dict=False,
        )[0]

    def cp_plan(self):
        """Ulysses context parallelism. The stock Qwen-Image plan without its Qwen-only keys, with one change: the text split is at every
        block. Qwen-Image's blocks return the text they were given, so splitting it at the first block carries on; a Nucleus block
        returns only the image stream, and the stock forward hands the *same full text tensor* to every block, so a split at block 0 alone
        leaves blocks 1 and later with the full text against a split rotary table (measured: a shape mismatch in the text key's rotary
        embedding at block 1). So the packed image tokens are split where the first block is called, the text tokens where each block is
        called (axis 1), the rotary table that ``pos_embed`` returns is split on axis 0 to match (the text length it sees is the full one,
        so the text positions are right), and the prediction is gathered on axis 1 at ``proj_out`` (the loss sees the full sequence on
        every rank). ``temb`` is per sample and is not split: the token-choice router reads ``cat(temb, x)`` for each local token. Each
        rank's queries are its image tokens; the keys and values it contributes are its image and text shards, which Ulysses all-gathers
        by head (the joint key order is ``[img0; txt0; img1; txt1; ...]``, to which full attention without a mask is invariant).
        """
        from diffusers.models._modeling_parallel import (
            ContextParallelInput,
            ContextParallelOutput,
        )

        return {
            "transformer_blocks.0": {
                "hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            },
            "transformer_blocks.*": {
                "encoder_hidden_states": ContextParallelInput(
                    split_dim=1, expected_dims=3, split_output=False
                ),
            },
            "pos_embed": {
                0: ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
                1: ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
            },
            "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
        }

    def check_cp_degrees(self, ulysses: int, ring: int) -> None:
        """Called by ``enable_context_parallel``: Nucleus runs Ulysses only (the ring loop is untested with image queries against
        image + text keys, which differ in length)."""
        if ring > 1:
            from primus.backends.diffusion.diffusers.attention.cp import (
                ContextParallelUnsupported,
            )

            raise ContextParallelUnsupported(
                f"Nucleus-Image ring context parallelism is not supported (parallelism.ring_degree {ring}): the image queries "
                "meet image + text keys of a different length, which the ring loop has not been checked for; use Ulysses only "
                "(ring_degree: 1) or train without context parallelism"
            )

    def _check_cp_inputs(self, latents, conditioning) -> None:
        """Under CP: refuse what cannot run, in readable text (diffusers' split hook would assert deep inside a hook).

        * ring degree above 1 (also refused when CP is enabled);
        * a text mask: the joint mask ``cat(image, text)`` does not follow the Ulysses key order ``[img0; txt0; img1; txt1; ...]``;
        * a clip or text length that does not divide by the CP degree (never padded: a pad would change the attention and the
          router's token set).
        """
        from primus.backends.diffusion.diffusers.attention.cp import (
            ContextParallelUnsupported,
            active_cp_degree,
            active_ring_degree,
            require_even_split,
        )

        degree = active_cp_degree(self)
        if degree == 1:
            return
        if active_ring_degree(self) > 1:
            self.check_cp_degrees(degree, active_ring_degree(self))
        if conditioning.get("encoder_hidden_states_mask") is not None:
            raise ContextParallelUnsupported(
                "Nucleus-Image under context parallelism takes no text mask (the joint image + text mask does not follow the "
                "Ulysses key order); pass equal-length prompts (an all-ones mask is dropped by the conditioning adapter) or "
                "train without context parallelism"
            )
        require_even_split(
            self, image_tokens=latents.shape[1], text_tokens=conditioning["encoder_hidden_states"].shape[1]
        )

    # ---- latents ---------------------------------------------------------------------------------
    def pack_latents(self, latents):
        """``[B, C, F, H, W]`` -> ``[B, F*(H/2)*(W/2), 4*C]``: 2x2 spatial patches as the pipeline's ``_pack_latents`` does, tokens in
        frame, row, column order (the order ``NucleusMoEEmbedRope`` lays its ``(F, H/2, W/2)`` positions out in), each token's
        features ordered ``(C, 2, 2)``. ``F = 1`` is the image packing, unchanged."""
        bsz, ch, frames, height, width = latents.shape
        if height % 2 or width % 2:
            raise ValueError(f"latent height and width must be even to pack, got {height}x{width}")
        x = latents.reshape(bsz, ch, frames, height // 2, 2, width // 2, 2).permute(0, 2, 3, 5, 1, 4, 6)
        return x.reshape(bsz, frames * (height // 2) * (width // 2), ch * 4)

    def unpack_latents(self, latents, conditioning):
        """Inverse of :meth:`pack_latents`; the ``(F, H/2, W/2)`` grid comes from ``conditioning["img_shapes"]``."""
        bsz, _, packed = latents.shape
        frames, h2, w2 = conditioning["img_shapes"][0]
        x = latents.reshape(bsz, frames, h2, w2, packed // 4, 2, 2).permute(0, 4, 1, 2, 5, 3, 6)
        return x.reshape(bsz, packed // 4, frames, h2 * 2, w2 * 2)

    def conditioning_adapter(self, normalize_latents: bool = False) -> NucleusConditioningAdapter:
        """Encoded datasets hold model-space latents (no normalisation statistics are known for this model)."""
        if normalize_latents:
            raise ValueError("Nucleus-Image has no latent normalisation statistics on this path")
        return NucleusConditioningAdapter(pack_fn=self.pack_latents, text_dim=self.config.joint_attention_dim)

    # ---- hooks -----------------------------------------------------------------------------------
    def fsdp_wrap_units(self):
        # a pipeline stage keeps its blocks in an nn.ModuleDict (original index keys): iterate the modules, not the keys
        blocks = self.transformer_blocks
        return list(blocks.values()) if isinstance(blocks, nn.ModuleDict) else list(blocks)

    def pp_plan(self) -> PpPlan:
        """Pipeline stages: blocks split contiguously, the embedders (``img_in``, ``txt_norm``, ``time_text_embed``) on the first
        stage, the output norm and projection on the last, the parameter-free ``pos_embed`` on every stage (it rebuilds the
        rotary table from ``stage_kwargs``).

        **Under context parallelism** (``Capabilities.pp_cp``) the stage entry needs no code of its own: ``cp_plan`` hooks the block, ``pos_embed``
        and ``proj_out`` *module instances* (at build order 260, before the pipeline trim at 350, so the hooks sit on the blocks a stage keeps
        and the other stages' blocks are dropped with theirs), and the stage forward calls them by keyword like the stock forward. The first
        stage's block 0 splits the image tokens, every block splits the text, ``pos_embed`` splits the rotary table, the last stage's ``proj_out``
        gathers the prediction. The carry between two stages is therefore the CP-local one of :func:`nucleus_cp_carry_meta` (image ``S/cp``, the
        text at its full length, ``temb`` unsplit), and ``check_inputs`` makes the refusals ``predict`` makes.
        """
        return PpPlan(
            blocks="transformer_blocks",
            prologue=("img_in", "txt_norm", "time_text_embed"),
            epilogue=("norm_out", "proj_out"),
            forward=nucleus_stage_forward,
            first_args=nucleus_first_args,
            stage_kwargs=nucleus_stage_kwargs,
            check_inputs=nucleus_pp_check_inputs,
        )

    def pp_block_costs(self, image_tokens=None, text_tokens=None):
        """Analytic per-block costs for ``balance: cost``: forward FLOPs of one token with the **active** experts only (the
        packed expert weights are 3-D parameters the default count cannot see), and the bytes one token moves through the
        expert-parallel all-to-alls (dispatch + combine, at the activation width of 2 bytes). Total parameters, which decide memory,
        are counted from the modules by the layout report. Shapes only: works on a meta model.

        **Attention term.** The linear layers cost the same per token at any sequence length; the joint attention does not: an image
        token's query meets all ``image_tokens + text_tokens`` keys, ``4 * (image_tokens + text_tokens) * inner_dim`` forward FLOPs per
        token (QK^T and PV; the projections are in the linear count). At 32,760 tokens of a 6144-wide MoE block the attention is about
        half of the block's FLOPs (about two-thirds at 75,600), so a layout balanced on the linear count alone misjudges the blocks. The
        lengths are the arguments, else the synthetic source's ``(F, H/2, W/2)`` grid and ``text_len``
        (``primus_diffusion_data.synthetic``), each resolved on its own: an argument that is given wins, the other comes from the
        synthetic source (0 text tokens without one); with no image length the term is zero (the linear-only count, which is also
        the behaviour before this term).

        **Multiplicity.** Once the lengths are known every layer is counted at its real multiplicity per image token: the
        modulation (``img_mod``, ``time_text_embed``, ``norm_out``) runs once per sample, so it weighs ``1 / image_tokens``; the
        text-side layers (``encoder_proj``, ``add_k_proj``, ``add_v_proj``, ``txt_norm``) run on ``text_tokens`` tokens, so they weigh
        ``text_tokens / image_tokens``. Without lengths the old per-token count is kept.

        **Unit and CP.** The unit is forward FLOPs (the same as the default count); backward and kernel-efficiency weights belong to the
        projection tool. Under context parallelism each local query still sees all keys, so ``image_tokens`` is the full clip, never
        ``S / cp``."""
        from primus.backends.diffusion.diffusers.metrics.flops import layer_flops

        if image_tokens is None or text_tokens is None:
            synthetic_image, synthetic_text = _synthetic_tokens()
            image_tokens = synthetic_image if image_tokens is None else image_tokens
            text_tokens = synthetic_text if text_tokens is None else text_tokens
        keys = int(image_tokens) + int(text_tokens or 0) if image_tokens else 0
        # multiplicity per image token of the per-sample and per-text-token layers (1.0 each when the length is unknown)
        per_sample = 1.0 / int(image_tokens) if image_tokens else 1.0
        per_text = int(text_tokens or 0) / int(image_tokens) if image_tokens else 1.0

        if not image_tokens:
            from primus.backends.diffusion.diffusers import options

            if options.get("primus_diffusion_pp.balance") == "cost" and not _NO_LENGTH_WARNED:
                _NO_LENGTH_WARNED.append(True)
                logging.getLogger(__name__).warning(
                    "pp_block_costs: no image-token count (the data source is not synthetic), so the attention term is zero and "
                    "balance: cost sees the linear count only"
                )

        def weight(name):
            segs = name.split(".")
            if "img_mod" in segs or "time_text_embed" in segs or "norm_out" in segs:
                return per_sample
            if segs[-1] in ("encoder_proj", "add_k_proj", "add_v_proj", "txt_norm"):
                return per_text
            return 1.0

        blocks = self.transformer_blocks
        blocks = list(blocks.values()) if isinstance(blocks, nn.ModuleDict) else list(blocks)
        flops, a2a = [], []
        for block in blocks:
            f = float(sum(layer_flops(m, 1) * weight(n) for n, m in block.named_modules()))
            f += (
                4.0
                * keys
                * sum(m.inner_dim for m in block.modules() if hasattr(m, "inner_dim") and hasattr(m, "to_q"))
            )
            moved = 0.0
            for layer in (m for m in block.modules() if isinstance(m, (NucleusMoELayer, TokenChoiceMoE))):
                experts = layer.experts
                # one expert's tensor (the shape after the leading expert dim): a local-slice build holds fewer experts than
                # ``num_experts`` counts, so numel // num_experts would undercount
                per_expert = 2.0 * sum(math.prod(getattr(experts, n).shape[1:]) for n in EXPERT_WEIGHTS)
                active = _active_experts_per_token(layer)
                f += active * per_expert
                moved += (
                    2.0 * active * 2 * experts.gate_up_proj.shape[1]
                )  # dispatch + combine, bf16, hidden wide
            flops.append(f)
            a2a.append(moved)
        from primus.backends.diffusion.diffusers.distributed.pp_layout import PpCosts

        def part(names):
            return float(
                sum(
                    layer_flops(m, 1) * weight(f"{n}.{k}" if k else n)
                    for n in names
                    for k, m in getattr(self, n).named_modules()
                )
            )

        plan = self.pp_plan()
        return PpCosts(tuple(flops), part(plan.prologue), part(plan.epilogue), tuple(a2a))

    def ac_keep_self_attention_refusal(self):
        """``primus_diffusion_parallel.keep_self_attention_outputs`` is refused for this model at setup (``fsdp.apply_activation_checkpointing``
        asks this hook): the joint attention builds its key from the image tokens followed by the text tokens, and its query from the image
        tokens only, so query and key never have the same shape. The selective-AC policy keeps an attention forward only when they do, so
        it would keep none (a run with the key on recomputes every attention forward, as plain activation checkpointing does).
        """
        return "its attention keys hold the text tokens after the image tokens, so query and key differ in length"

    def grad_free_prefixes(self):
        """Modules no gradient reaches: the attention of every block builds a ``norm_added_q`` (a text-query norm) that the stock
        processor never applies (the text stream is keys and values only, ``norm_added_k`` is applied), so its ``.grad`` stays ``None``.
        The trainer reads this declaration (``ddp`` and ``zero1`` set ``find_unused_parameters``; without it they stop at step 2 with "Expected
        to have finished reduction"). Only a norm: no linear or convolution is in it, so a FLOPs count that reads it as forward-only is
        unchanged."""
        return tuple(f"transformer_blocks.{i}.attn.norm_added_q" for i in range(self.config.num_layers))

    def ep_plan(self):
        """The MoE layers (``img_mlp`` of every block the dense/MoE strategy made a MoE block), found by type so an
        activation-checkpoint wrapper around a block does not hide them. A layer swapped to token choice
        (``to_token_choice``) stays in the plan."""
        return [m for m in self.modules() if isinstance(m, (NucleusMoELayer, TokenChoiceMoE))]

    def to_token_choice(self, top_k=None, shared_expert=None) -> None:
        """``primus_diffusion_moe.router: token_choice``: swap every MoE layer to ``NucleusTokenChoiceMoE`` in place (see
        ``token_choice.py``: the DeepSeek-V3-style preset, ``top_k`` and ``shared_expert`` from the YAML; ``None`` = the preset, a shared
        expert kept). ``top_k`` is the same for every layer. On a model that is already swapped (a token-choice checkpoint) a given
        ``top_k`` replaces the layers' and a ``shared_expert`` that disagrees with the layers is refused."""
        from primus.backends.diffusion.diffusers.models.nucleus_image.moe_dtype import (
            output_dtype_is_compute,
        )
        from primus.backends.diffusion.diffusers.models.nucleus_image.token_choice import (
            retarget_layer,
            swap_layer,
        )

        # ``primus_diffusion_moe.output_dtype: compute`` rounds the layers' output to the autocast dtype (``moe_dtype.py``)
        cast_output = output_dtype_is_compute()
        for layer in self.ep_plan():
            if isinstance(layer, NucleusMoELayer):
                swap_layer(layer, top_k, True if shared_expert is None else shared_expert, cast_output)
            else:
                retarget_layer(layer, top_k, shared_expert, cast_output)
        layers = [m for m in self.modules() if isinstance(m, TokenChoiceMoE)]
        if layers:
            # the effective settings live on the root: a pipeline stage that is trimmed to dense blocks later still knows them (the export
            # is written from rank 0, whose stage may hold no MoE layer)
            cfg = layers[0].gate.cfg
            self._token_choice_settings = {
                "router": "token_choice",
                "top_k": int(cfg.top_k),
                "shared_expert": layers[0].shared_expert is not None,
                "score_func": cfg.score_func,
                "norm_topk_prob": bool(cfg.norm_topk_prob),
                "route_scale": float(cfg.route_scale),
            }

    def token_choice_marker(self):
        """The marker of an export (``None`` for an expert-choice model): the settings ``to_token_choice`` stored on the root. The layers this
        rank still holds must agree with them (a pipeline stage may hold none); a model with token-choice layers but no stored settings is
        refused rather than guessed."""
        stored = self.__dict__.get("_token_choice_settings")
        layers = [m for m in self.modules() if isinstance(m, TokenChoiceMoE)]
        if stored is None:
            if layers:
                raise RuntimeError(
                    "a token-choice Nucleus-Image model without the settings to_token_choice stores: build it with to_token_choice"
                )
            return None
        for layer in layers:
            cfg = layer.gate.cfg
            seen = {
                "router": "token_choice",
                "top_k": int(cfg.top_k),
                "shared_expert": layer.shared_expert is not None,
                "score_func": cfg.score_func,
                "norm_topk_prob": bool(cfg.norm_topk_prob),
                "route_scale": float(cfg.route_scale),
            }
            if seen != stored:
                raise ValueError(
                    f"the token-choice layers disagree on their settings: {seen} vs {stored} (one top_k for every layer)"
                )
        return dict(stored)

    def write_token_choice_marker(self, directory: str) -> None:
        """Write the marker (atomically) for a token-choice model; for an expert-choice model remove a stale marker an earlier export left
        in ``directory`` (the exporter owns that output file), so the directory is not loaded as token choice.
        """
        marker = self.token_choice_marker()
        path = os.path.join(directory, TC_MARKER)
        if marker is None:
            if os.path.isfile(path):
                os.remove(path)
            return
        with open(path + ".tmp", "w") as f:
            json.dump(marker, f)
        os.replace(path + ".tmp", path)

    def save_pretrained(self, save_directory, *args, **kwargs):
        """Stock ``save_pretrained`` plus, for a token-choice model, the ``primus_nucleus_token_choice.json`` marker. Stock diffusers
        ignores the marker and rebuilds the expert-choice model: it drops the bias buffers and re-initialises a missing shared expert,
        with a warning only. ``load`` reads the marker and swaps before loading."""
        # the marker first: weights that landed always have it next to them
        if kwargs.get("is_main_process", True):
            os.makedirs(str(save_directory), exist_ok=True)
            self.write_token_choice_marker(str(save_directory))
        return super().save_pretrained(save_directory, *args, **kwargs)

    def init_router(self, seed) -> None:
        """Token-choice random init of the router weights: ``N(0, ROUTER_INIT_STD)`` in fp32, one CPU generator per MoE layer seeded by
        ``expert_seed(seed, layer, "router", 0)`` (``layer`` = the index in the global ``ep_plan()`` order), so the values depend on neither
        the pipeline split nor the expert-parallel degree. Called by ``load`` for a random-init model when the router is token-choice (the
        expert-choice init keeps the stock ``nn.Linear`` weights)."""
        from primus.backends.diffusion.diffusers.distributed.ep import expert_seed

        with torch.no_grad():
            for li, layer in enumerate(self.ep_plan()):
                weight = layer.gate.weight
                gen = torch.Generator().manual_seed(expert_seed(int(seed), li, "router", 0))
                tmp = torch.empty(weight.shape, dtype=torch.float32)
                tmp.normal_(0.0, ROUTER_INIT_STD, generator=gen)
                weight.copy_(tmp)

    def copy_runtime_settings(self, other: "PrimusNucleusMoEImageTransformer") -> None:
        """The export path rebuilds the stock model from this one's config and loads the gathered weights into it: a token-choice model
        has the bias buffers and maybe no shared expert, so ``other`` gets the same swap."""
        marker = self.token_choice_marker()
        if marker is not None:
            other.to_token_choice(top_k=marker["top_k"], shared_expert=marker["shared_expert"])

    def init_experts(self, seed=None) -> None:
        """Draw every packed expert weight from ``N(0, 0.02)``, one generator per global expert (``seed``, layer, weight,
        expert index): a local-slice build (``local_experts``) gets the same values as the same rows of the full build.
        ``seed`` ``None``: drawn from the current CPU generator state."""
        from primus.backends.diffusion.diffusers.distributed.ep import (
            init_experts_by_global_index,
        )

        if seed is None:
            seed = int(torch.randint(0, 2**31 - 1, (1,)))
        init_experts_by_global_index(self.ep_plan(), int(seed), EXPERT_INIT_STD, EXPERT_WEIGHTS)

    @staticmethod
    def _check_prediction_width(model) -> None:
        if model.proj_out.out_features != model.img_in.in_features:
            raise ValueError(
                f"model.config.arch: the prediction is {model.proj_out.out_features} wide per token "
                f"(patch_size^2 x out_channels = {model.config.patch_size}^2 x {model.out_channels}) but the packed latents "
                f"are in_channels = {model.img_in.in_features}: the flow-matching target would not match (set out_channels "
                f"to in_channels / patch_size^2 = {model.img_in.in_features // model.config.patch_size ** 2})"
            )

    @classmethod
    def load(cls, config, torch_dtype=None, ep_slice=None, meta=False) -> "PrimusNucleusMoEImageTransformer":
        """``_load`` (below), then, with ``primus_diffusion_moe.output_dtype: compute``, the stock expert-choice layers swapped to
        ``NucleusExpertChoiceMoE``: their output keeps the dtype a dense FFN returns under autocast (``moe_dtype.py``). With the default
        (``stock``) the layers stay the stock ones. One place for every build path (random init, checkpoint, local slice, meta build).
        """
        from primus.backends.diffusion.diffusers.models.nucleus_image.moe_dtype import (
            output_dtype_is_compute,
            swap_expert_choice_layers,
        )

        model = cls._load(config, torch_dtype, ep_slice, meta)
        if output_dtype_is_compute():
            swap_expert_choice_layers(model)
        return model

    @classmethod
    def _load(cls, config, torch_dtype=None, ep_slice=None, meta=False) -> "PrimusNucleusMoEImageTransformer":
        """Build the model from ``model.config``.

        * ``load_from_pretrained_path`` set: ``from_pretrained`` on a diffusers-format directory or hub id, refusing a
          checkpoint whose keys differ from the model's, except the router-bias keys (and, without a shared expert, the
          shared-expert keys) of a token-choice export (``arch`` and ``seed`` are rejected: the weights come from the
          checkpoint).
        * otherwise a random-init model: ``arch`` (diffusers constructor overrides; the stock defaults are the 24-layer,
          128-expert model) and ``seed`` (required: every rank must draw the same weights, the experts included).

        ``meta`` (the trainer under ``pp_size > 1``; ``True`` or ``"meta"`` = strict): build on the meta device (the experts
        as the local slice under ``ep_slice``) and let the build hooks allocate and fill only the stage's blocks; the random
        init is then per module and per global expert (``models/meta_build.py``), the same for any pipeline layout. A checkpoint
        that is not a local safetensors directory is built in full unless ``meta == "meta"``.
        """
        path = config.get("load_from_pretrained_path")
        if path:
            given = [k for k in ("arch", "seed") if k in config]
            if given:
                raise ValueError(
                    f"model.config {given} apply to random init, but load_from_pretrained_path is set: remove them"
                )
            subfolder = resolve_subfolder(path, config.get("subfolder"))
            kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
            directory = os.path.join(path, subfolder) if subfolder else path
            marker = _read_marker(directory)
            files = _checkpoint_files(directory) if os.path.isdir(directory) else None
            if marker is not None and files is None:
                raise ValueError(
                    f"{directory!r} is a token-choice export ({TC_MARKER}) but holds no safetensors the bias buffers can be read "
                    "from: stock loading would silently turn it into the expert-choice model (use a local safetensors directory)"
                )
            if meta and marker is not None:
                # the meta build checks the files against the expert-choice module tree and knows no bias buffers: a token-choice
                # export is built in full (the build hooks still trim); strict meta refuses it
                if meta == "meta":
                    raise ValueError(
                        f"primus_diffusion_pp.build: meta does not support a token-choice export ({directory!r} has {TC_MARKER}): "
                        "use build: auto or full"
                    )
                meta = False
            if meta:
                from primus.backends.diffusion.diffusers.models import meta_build

                context = (lambda: local_experts(*ep_slice)) if ep_slice is not None else None
                model = meta_build.pretrained_on_meta(
                    cls, path, subfolder, torch_dtype, meta, ep_slice=ep_slice, context=context
                )
                if model is not None:
                    return model
            if ep_slice is not None and files is not None:
                model_config = cls.load_config(path, subfolder=subfolder)
                with local_experts(*ep_slice):
                    model = cls.from_config(model_config)
                if marker is not None:
                    model.to_token_choice(top_k=marker["top_k"], shared_expert=marker["shared_expert"])
                    _check_marker_settings(model, marker, directory)
                load_local_checkpoint(model, directory, ep_slice, files)
                return model.to(torch_dtype) if torch_dtype is not None else model
            # a hub id or a .bin checkpoint (or no EP slice): the full build; apply_ep slices it. A key the checkpoint lacks
            # or the model does not have is refused, as the expert-slice path above does
            if marker is None:
                return load_pretrained_strict(cls, path, subfolder=subfolder, **kwargs)
            # a token-choice export differs from the expert-choice module tree that from_pretrained builds in exactly two
            # kinds of key: its router bias (unexpected) and, without a shared expert, the shared-expert keys (missing).
            # The swap below makes the tree match and _load_bias reads the bias from the files; every other key is strict
            model = load_pretrained_strict(
                cls,
                path,
                subfolder=subfolder,
                tolerate_unexpected=lambda key: key.endswith("e_score_correction_bias"),
                tolerate_missing=(
                    None if marker["shared_expert"] else lambda key: ".img_mlp.shared_expert." in key
                ),
                **kwargs,
            )
            model.to_token_choice(top_k=marker["top_k"], shared_expert=marker["shared_expert"])
            _check_marker_settings(model, marker, directory)
            _load_bias(model, directory, files)
            return model
        seed = config.get("seed")
        if seed is None:
            raise ValueError(
                "model.config.seed is required for a random-init Nucleus-Image model (every rank must draw the same "
                "weights, the experts included)"
            )
        if meta:
            from primus.backends.diffusion.diffusers.models import meta_build

            def factory():
                with local_experts(*ep_slice) if ep_slice is not None else contextlib.nullcontext():
                    return cls(**dict(config.get("arch") or {}))

            model = meta_build.build_on_meta(
                factory, meta_build.MetaBuild(seed=int(seed), ep_slice=ep_slice), torch_dtype
            )
            cls._check_prediction_width(model)
            return model
        torch.manual_seed(int(seed))
        with local_experts(*ep_slice) if ep_slice is not None else contextlib.nullcontext():
            model = cls(**dict(config.get("arch") or {}))
        cls._check_prediction_width(model)
        model.init_experts(int(seed))
        from primus.backends.diffusion.diffusers.distributed.ep import EpConfig

        if EpConfig.from_options().router == "token_choice":
            model.init_router(int(seed))
        if torch_dtype is not None:
            model = model.to(torch_dtype)
        return model
