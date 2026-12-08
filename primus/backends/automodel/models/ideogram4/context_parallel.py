###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Context parallelism (Ulysses) for Ideogram-4.

WHY THIS IS ALL IT TAKES:
  AutoModel's diffusion context-parallel support delegates to diffusers' parallel
  config, which refuses to enable CP unless the transformer declares a ``_cp_plan``.
  Everything else CP needs already exists upstream: the device mesh with a ``cp``
  axis, FSDP2 gradient synchronization over the combined shard-and-CP dimension,
  the per-data-parallel-rank generator reseed, and the loss correction for the
  extra ranks now sharing a sample. Ideogram-4 simply has no plan, and that -- not
  anything missing in the machinery -- is the only reason CP is unreachable for it.

  So this module supplies a plan, from Primus, leaving diffusers untouched.

THE PLAN, ENTRY BY ENTRY. Ideogram-4 is a SINGLE-STREAM model: hidden states, the
encoder features, the position ids, the segment ids and the indicator are all
length-L along the SAME packed sequence axis. There is no separate text stream to
leave alone, unlike the dual-stream models whose plans this otherwise resembles.
Every per-token input combined elementwise with the hidden states therefore has to
be split with them, or shapes stop matching the moment the root forward applies
the indicator-derived masks.

  * hidden_states, encoder_hidden_states, indicator -- split at the ROOT. The root
    forward derives the token masks from the indicator and applies them to the
    other two before the first block, so all three have to be sliced at the same
    point.

  * segment_ids -- deliberately NOT split. This is the one entry whose ABSENCE is
    load-bearing; see below.

  * position_ids -- also not split. Instead the two OUTPUTS of the rotary embedding
    are split. Rotary embeddings are applied to queries and keys BEFORE the Ulysses
    exchange, so the cosines and sines have to end up local and aligned with the
    local tokens. Splitting the output rather than the input also leaves the
    module's deliberately float32, autocast-disabled arithmetic operating on
    exactly the tensor it was written for -- it needs that precision because image
    positions start at a large offset, far enough out that float16 cannot represent
    adjacent positions distinctly.

  * timestep -- not split, and must not be. The adapter passes it per sample, shape
    (B,), which the root forward unsqueezes and broadcasts. Models whose plans DO
    split the timestep do so because theirs is per token. Nothing about installing
    the plan would notice the difference, so a forward pre-hook asserts it rather
    than letting a per-token timestep be mis-sliced.

  * final_layer -- the gather point, this model's equivalent of the output
    projection the other plans gather at. Nothing follows it but the output
    wrapper, so gathering there restores the full-length result.

WHY segment_ids STAYS WHOLE, since this is the subtle one:
  Ulysses attention computes a local head count and then does the all-to-all, so
  AFTER the exchange each rank holds the FULL sequence with a SUBSET of the heads.
  Attention therefore wants a full-length mask. The root forward builds the mask by
  comparing segment ids against themselves, which comes out full-length exactly
  when segment_ids is left unsplit while the hidden states are split. Splitting it
  too would produce a mask of local-by-local size. diffusers all-gathers a mask that
  arrives at local key-value length, which turns that into a local-by-full mask
  against full-length queries. With diffusers 0.39 and the native backend, the first
  forward then fails with a shape error. That error comes from diffusers' current
  mask handling, not from anything this module guarantees, so the convention is
  stated here and pinned by a test instead.

THE VARIABLE-LENGTH PROCESSOR UNDER CP, AND WHEN IT IS STILL REFUSED:
  That processor calls the flash-attention kernel directly and never reaches
  diffusers' attention dispatch -- which is where the Ulysses all-to-all lives. So
  it carries its own exchange (``varlen_cp.py``) around the kernel, on its
  precomputed-packing path. Anything else would not be an error: the plan's hooks
  still split the inputs, the processor attends only WITHIN each rank's shard, the
  output is gathered, and training proceeds on a loss curve that looks plausible --
  through the gated residual stream the output moves by about 1.5% while the
  attention weights' own gradients are off by about 100%. diffusers' own capability
  check cannot catch any of this, because the dispatch it guards was bypassed.
  Hence the refusal of the configurations without that path: the packing off, a
  ring degree, or the processor left on the class with its setting off.

  The packing has to describe the PADDED rows. The adapter builds it before this
  module's padding runs, so the padding rebuilds it; with the reserved pad column
  the packed length is odd at both benchmark resolutions, so that happens on every
  CP run.

CONSTRAINTS WORTH KNOWING BEFORE CONFIGURING A RUN, none of them imposed here:
  * Ulysses only. A ring degree above one is rejected upstream.
  * FSDP2 only. DDP with CP is rejected upstream, so this and the DDP/ZeRO-1 path
    are mutually exclusive.
  * Ulysses shards HEADS, so on the stock attention path the CP degree has to
    divide both the world size and the attention head count. The head count, 18,
    is not a power of two, which is the binding constraint: on a single eight-GPU
    node it leaves 2 as the only usable degree above one. The variable-length
    processor zero-pads the heads to a multiple of the degree instead (20 at CP 4,
    24 at CP 8), so with it the degree only has to divide the world size.
  * The packed sequence is equipartitioned, so its length has to be divisible by the
    CP degree. This module left-pads the adapter's packed batch to that multiple
    once CP is switched on; nothing in the config has to be sized by hand.

Installed whenever the run is an Ideogram-4 one, with no setting of its own:
attaching a class attribute costs nothing and stays inert until a config asks
for a CP degree above one.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusIdeogramCP]"

# Set on the model instance by enable_parallelism, which upstream calls only for a
# degree above one, so a second model in the same process (an EMA copy, an eval
# pipeline) keeps its own. The adapter reads it to left-pad the packed sequence;
# the plan itself cannot, because the tensors are built before its hooks run.
_MULTIPLE_ATTR = "_primus_cp_sequence_multiple"
_HOOK_ATTR = "_primus_cp_timestep_hook"


def sequence_multiple(model) -> int:
    """Packed-sequence multiple required by this model's context-parallel degree.

    1 for a model that never enabled CP. Looks through a ``module`` or ``_orig_mod``
    wrapper, since the adapter may be handed one.
    """
    for candidate in (model, getattr(model, "module", None), getattr(model, "_orig_mod", None)):
        if candidate is not None and hasattr(candidate, _MULTIPLE_ATTR):
            return int(getattr(candidate, _MULTIPLE_ATTR))
    return 1


def _degree_of(config) -> int:
    """Ring times Ulysses, which is the equipartition the plan will apply.

    Takes a context-parallel config or the parallel config diffusers wraps one in.
    """
    if config is None:
        return 1
    config = getattr(config, "context_parallel_config", None) or config
    ring = int(getattr(config, "ring_degree", 1) or 1)
    ulysses = int(getattr(config, "ulysses_degree", 1) or 1)
    return max(1, ring * ulysses)


_pad_logged = False


def pad_prepared_inputs(inputs, multiple: int):
    """Left-pad a prepared Ideogram batch so its packed length is a multiple of ``multiple``.

    The adapter has already right-aligned the caption inside the text region, so
    columns added on the left are padding and the image tokens stay at the tail,
    which is where the loss slices them. A multiple of one, and a length that is
    already divisible, are returned unchanged.
    """
    if multiple <= 1:
        return inputs
    max_text = int(inputs["_max_text"])
    num_image_tokens = int(inputs["_grid_h"]) * int(inputs["_grid_w"])
    remainder = (max_text + num_image_tokens) % multiple
    if remainder == 0:
        return inputs
    extra = multiple - remainder

    import torch

    from primus.backends.automodel.models.ideogram4.adapter import _layout_constants

    _, _, _, padding_id = _layout_constants()

    def _left(name, fill):
        tensor = inputs[name]
        shape = list(tensor.shape)
        shape[1] = extra
        return torch.cat([tensor.new_full(shape, fill), tensor], dim=1)

    padded = dict(inputs)
    padded["hidden_states"] = _left("hidden_states", 0)
    padded["encoder_hidden_states"] = _left("encoder_hidden_states", 0)
    padded["position_ids"] = _left("position_ids", 0)
    padded["indicator"] = _left("indicator", 0)
    padded["segment_ids"] = _left("segment_ids", padding_id)
    padded["_max_text"] = max_text + extra
    # The adapter built the packing for the unpadded rows. Left as it was, every
    # boundary after the first row would be off by the padding, without raising.
    if inputs.get("_cu_seqlens") is not None:
        from primus.backends.automodel.models.ideogram4.cu_seqlens import (
            left_pad_cu_seqlens,
        )

        padded["_cu_seqlens"] = left_pad_cu_seqlens(inputs["_cu_seqlens"], max_text + num_image_tokens, extra)
        if inputs.get("_max_seqlen") is not None:
            padded["_max_seqlen"] = int(inputs["_max_seqlen"]) + extra

    global _pad_logged
    if not _pad_logged:
        _pad_logged = True
        logger.info(
            "%s left-padded the packed sequence by %d so its length %d is divisible "
            "by the context-parallel degree (text %d, image %d).",
            _LOG_PREFIX,
            extra,
            max_text + extra + num_image_tokens,
            max_text + extra,
            num_image_tokens,
        )
    return padded


def _install_input_padding(adapter_cls) -> None:
    """Wrap the adapter's forward once.

    The forward is handed the model, whose own degree decides the padding, so the
    wrap is inert for every model that never enabled CP.
    """
    if getattr(adapter_cls, "_primus_cp_pad_wrapped", False):
        return
    original = adapter_cls.forward

    def forward(self, model, inputs):
        return original(self, model, pad_prepared_inputs(inputs, sequence_multiple(model)))

    adapter_cls.forward = forward
    adapter_cls._primus_cp_pad_wrapped = True


def _build_cp_plan():
    """Build the diffusers context-parallel plan.

    Imported lazily so this module stays importable without diffusers, which is
    what lets the patch condition be answered during discovery.
    """
    from diffusers.models._modeling_parallel import (
        ContextParallelInput,
        ContextParallelOutput,
    )

    return {
        # Root forward inputs. All three are per-token on the same packed axis and
        # are combined with each other before the first block, so they split
        # together. segment_ids and position_ids are absent on purpose; the module
        # docstring says why for each.
        "": {
            "hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            "encoder_hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            "indicator": ContextParallelInput(split_dim=1, expected_dims=2, split_output=False),
        },
        # The rotary embedding returns a cosine and a sine. Split what it produced
        # rather than what it consumed, so the embedding is applied to the local
        # tokens before the all-to-all.
        "rotary_emb": {
            0: ContextParallelInput(split_dim=1, expected_dims=3, split_output=True),
            1: ContextParallelInput(split_dim=1, expected_dims=3, split_output=True),
        },
        # Gather back to full length; nothing follows this but the output wrapper.
        "final_layer": ContextParallelOutput(gather_dim=1, expected_dims=3),
    }


def _varlen_attention_in_use():
    """Why the variable-length attention processor is in effect, or None.

    ``"requested"`` when the setting is on, ``"installed"`` when it is off but the
    processor is in place anyway. Checks the installed state and not only the
    request, so that the refusal is about what is TRUE rather than what was asked
    for: the processor patches a class default, which outlives the setting that
    caused it.
    """
    from primus.backends.automodel.models.ideogram4 import _varlen_common

    if _varlen_common.is_varlen_attn_enabled():
        return "requested"

    try:
        from diffusers.models.transformers.transformer_ideogram4 import (
            Ideogram4Attention,
        )
    except ImportError:
        return None
    return "installed" if getattr(Ideogram4Attention, "_primus_varlen_installed", False) else None


def _ring_degree_of(config) -> int:
    if config is None:
        return 1
    config = getattr(config, "context_parallel_config", None) or config
    return int(getattr(config, "ring_degree", 1) or 1)


def _refuse_varlen_combination(config=None) -> None:
    """Refuse the combinations of CP and the variable-length processor that are wrong.

    The processor carries its own Ulysses exchange (``varlen_cp.py``), but only on
    its precomputed-packing path and only for Ulysses, so CP is refused when the
    packing is off, when a ring degree is asked for, and when the processor is on
    the class without the setting (the adapter then builds no packing). Raised at
    the moment CP is switched on rather than at install time, because installing
    the plan is harmless -- it is enabling CP that makes the combination wrong.
    """
    from primus.backends.automodel.models.ideogram4 import _varlen_common

    reason = _varlen_attention_in_use()
    if reason is None:
        return
    if reason == "requested":
        if _ring_degree_of(config) > 1:
            problem = "supports Ulysses context parallelism only, and a ring degree above one was requested."
            remedy = "Use cp_ring_degree 1, or turn primus_ideogram4.varlen_attention off."
        elif not _varlen_common.precompute_cu_seqlens_enabled():
            problem = (
                "runs under context parallelism only on the adapter's precomputed packing, "
                "and primus_ideogram4.precompute_cu_seqlens is off."
            )
            remedy = (
                "Turn primus_ideogram4.precompute_cu_seqlens on, or set the context-parallel degree to 1."
            )
        else:
            return
    else:
        problem = (
            "is installed on the attention class, but primus_ideogram4.varlen_attention is off, so "
            "the adapter publishes no packing for it."
        )
        remedy = (
            "The processor stays on the class until the process exits, so turning the setting "
            "off now changes nothing. Restart with the setting off to run CP on the stock "
            "path, or turn it back on."
        )
    raise ValueError(
        "Context parallelism cannot be used with this configuration of the Ideogram-4 "
        "variable-length attention processor: it " + problem + " Each rank would otherwise "
        "attend only within its own shard of the sequence and training would produce wrong "
        "gradients WITHOUT raising anywhere. " + remedy
    )


def _assert_timestep_is_per_sample(timestep) -> None:
    """The plan leaves the timestep unsplit, which is correct only while it is (B,)."""
    if timestep is None or not hasattr(timestep, "dim") or timestep.dim() == 1:
        return
    raise ValueError(
        f"Context parallelism expects a per-sample timestep of shape (B,), got "
        f"{tuple(timestep.shape)}. A per-token timestep is broadcast against the "
        "sequence axis and would have to be split in the context-parallel plan, the "
        "way the plans for per-token-timestep models do it. It is left unsplit here "
        "because the Ideogram-4 adapter passes one value per sample."
    )


def _timestep_pre_hook(module, args, kwargs):
    """Check the plan's unsplit-timestep assumption on every forward.

    Registered as a pre-hook on the instance, deliberately NOT by wrapping the
    forward: diffusers resolves the root plan's named inputs against the forward
    SIGNATURE, so a wrapper taking ``*args, **kwargs`` would hide
    ``encoder_hidden_states`` and ``indicator`` from it and quietly leave them
    unsplit -- turning a guard into the very class of bug it guards against.
    """
    timestep = kwargs.get("timestep")
    if timestep is None and len(args) >= 2:
        timestep = args[1]
    _assert_timestep_is_per_sample(timestep)
    return None


def _wrap_enable_parallelism(model_cls) -> None:
    """Wrap the enable-parallelism entry point once.

    Upstream calls it only for a CP degree above one. The wrap refuses the
    variable-length combination before the original runs, then records the degree
    and registers the timestep guard on the instance once the original accepts the
    config, so a refused enable leaves the model unpadded and unhooked.
    """
    if getattr(model_cls, "_primus_cp_enable_wrapped", False):
        return
    original = model_cls.enable_parallelism

    def enable_parallelism(self, *args, **kwargs):
        _refuse_varlen_combination(kwargs.get("config", args[0] if args else None))
        result = original(self, *args, **kwargs)
        # Read back what the original stored rather than the argument: diffusers
        # wraps a bare context-parallel config in its parallel config.
        degree = _degree_of(getattr(self, "_parallel_config", None) or kwargs.get("config"))
        setattr(self, _MULTIPLE_ATTR, degree)
        # One guard per instance, however often CP is enabled on it.
        if getattr(self, _HOOK_ATTR, None) is None:
            setattr(self, _HOOK_ATTR, self.register_forward_pre_hook(_timestep_pre_hook, with_kwargs=True))
        logger.info(
            "%s context parallelism is on (degree %d). The adapter left-pads the "
            "packed sequence to a multiple of that degree.",
            _LOG_PREFIX,
            degree,
        )
        return result

    model_cls.enable_parallelism = enable_parallelism
    model_cls._primus_cp_enable_wrapped = True


def install() -> bool:
    """Attach a context-parallel plan to Ideogram-4, with its padding and guards.

    Sets the ``_cp_plan`` class attribute, which is what makes AutoModel's CP path
    accept this model at all; wraps the enable-parallelism entry point so that the
    two silently wrong configurations are rejected at the moment CP is switched
    on; and wraps the adapter's forward to pad the packed sequence to the degree.

    When diffusers ships its own plan, that plan is kept, and the padding and the
    guards are installed all the same: they hold whichever plan splits the
    sequence. Returns False only when diffusers lacks the model, so a run without
    it is unaffected. Idempotent, and edits no diffusers or AutoModel source.
    """
    try:
        from diffusers.models.transformers.transformer_ideogram4 import (
            Ideogram4Transformer2DModel,
        )
    except ImportError:
        return False

    if getattr(Ideogram4Transformer2DModel, "_primus_cp_installed", False):
        return True

    from primus.backends.automodel.models.ideogram4.adapter import (
        get_ideogram4_adapter_class,
    )

    plan = _build_cp_plan()
    shipped = getattr(Ideogram4Transformer2DModel, "_cp_plan", None)
    if shipped is None:
        Ideogram4Transformer2DModel._cp_plan = plan
    elif shipped != plan:
        logger.warning(
            "%s diffusers now ships a context-parallel plan for Ideogram-4; keeping it, "
            "and still installing the sequence padding and the two guards, which do not "
            "depend on whose plan splits the sequence. Re-check this module against the "
            "diffusers pin.",
            _LOG_PREFIX,
        )

    _wrap_enable_parallelism(Ideogram4Transformer2DModel)
    _install_input_padding(get_ideogram4_adapter_class())
    Ideogram4Transformer2DModel._primus_cp_installed = True

    logger.info(
        "%s context-parallel plan ready for Ideogram-4 (Ulysses). The CP degree has "
        "to divide the world size, and on the stock attention path the head count "
        "too; it is inert until a config asks for a degree above one.",
        _LOG_PREFIX,
    )
    return True
