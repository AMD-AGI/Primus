###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""HF -> Megatron mapping of the Muse Spark vision tower and projector.

HF keys (``model.`` prefix of ``MuseSparkForConditionalGeneration``) -> the keys of
:class:`MuseSparkVisionEncoder` under ``<target>`` (``vision.`` in ``MuseSparkModel``):

==================================================  ==============================================
``vision_tower.patch_embedder.patch_embedding``     ``vision_model.patch_embed.weight``
``vision_tower.patch_embedder.position_embedding_   ``vision_model.position_embeddings.weight``
table``
``vision_tower.ln_pre`` / ``ln_post``               ``vision_model.ln_pre`` / ``ln_post``
``vision_tower.layers.N.norm1`` / ``norm2``         ``decoder.layers.N.input_layernorm`` /
                                                    ``pre_mlp_layernorm`` (weight, bias)
``vision_tower.layers.N.attn.{q,k,v}_proj``         ``decoder.layers.N.self_attention.linear_qkv``
                                                    (per head: q, k, v; weight and bias)
``vision_tower.layers.N.attn.proj``                 ``decoder.layers.N.self_attention.linear_proj``
``vision_tower.layers.N.mlp.fc1`` / ``fc2``         ``decoder.layers.N.mlp.linear_fc1`` / ``fc2``
``vision_adapter.fc1`` / ``fc2``                    ``vision_projection.adapter_fc1`` / ``fc2``
``vision_projection``                               ``vision_projection.projection``
==================================================  ==============================================

(``decoder.`` keys are under ``vision_model.``.) ``perception_emb_norm`` has no weight.
Pure torch: no Megatron import, so the mapping is testable on the CPU.
"""

import torch

__all__ = ["VISION_MODULES", "vision_hf_prefix", "map_vision_state_dict", "vision_layer_index"]

# the HF modules of the vision path (beside language_model. under the wrapper's model.)
VISION_MODULES = ("vision_tower.", "vision_adapter.", "vision_projection.")


def vision_hf_prefix(text_prefix: str) -> str:
    """The wrapper prefix (``model.``) of the vision modules, from the text prefix
    (``model.language_model.``). A text-only checkpoint (``model.``) has no vision tower."""
    suffix = "language_model."
    if not text_prefix.endswith(suffix):
        raise ValueError(
            f"text prefix {text_prefix!r} does not end in a wrapper's {suffix!r} (e.g. 'model.language_model.'): "
            "no vision tower prefix (a text-only checkpoint has none)"
        )
    wrapper = text_prefix[: -len(suffix)]
    if not wrapper.endswith("."):
        # 'language_model.' alone (no wrapper) or 'xlanguage_model.': not the wrapper's text prefix
        raise ValueError(
            f"text prefix {text_prefix!r} has no wrapper before {suffix!r} (expected e.g. "
            "'model.language_model.'): no vision tower prefix"
        )
    return wrapper


def vision_layer_index(name: str, prefix: str):
    """The vision layer number of HF key ``name`` (``<prefix>vision_tower.layers.N.``), else None.
    The converter's store drops the layers a vision depth cut leaves out with it
    (``MappedStore(vision_num_layers=...)``)."""
    head = prefix + "vision_tower.layers."
    if not name.startswith(head):
        return None
    part = name[len(head) :].split(".", 1)[0]
    # a key under layers. without a layer number is not a layer's: None (the exact-mapping
    # check then reports it if nothing maps it)
    return int(part) if part.isascii() and part.isdecimal() else None


def map_vision_state_dict(
    get, prefix: str, num_layers: int, num_heads: int, target: str = "vision.", hidden_size: int = None
):
    """The Megatron state dict of the vision tower and projector.

    ``get(name)`` reads one HF tensor (and records it as consumed); ``prefix`` is the
    wrapper prefix (:func:`vision_hf_prefix`); ``num_layers`` the vision layers to map (a
    depth cut maps the first ones); ``num_heads`` the vision attention heads (the QKV rows
    are interleaved per head: q, k, v). Both must be positive integers (ValueError).
    ``hidden_size``: the config's vision width; the q / k / v weights must be ``hidden_size``
    square, so each head is ``hidden_size // num_heads`` rows. The weights do not record the
    head count (8 and 16 heads give the same shapes), so the config is its only source: a
    width that does not match it, or does not split into ``num_heads`` heads, is refused."""
    for name, value in (("num_layers", num_layers), ("num_heads", num_heads)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"map_vision_state_dict: {name} must be a positive integer, got {value!r}")
    t = prefix + "vision_tower."
    m = target + "vision_model."
    sd = {
        m + "patch_embed.weight": get(t + "patch_embedder.patch_embedding.weight"),
        m + "position_embeddings.weight": get(t + "patch_embedder.position_embedding_table.weight"),
    }
    for norm in ("ln_pre", "ln_post"):
        for p in ("weight", "bias"):
            sd[f"{m}{norm}.{p}"] = get(f"{t}{norm}.{p}")
    for n in range(num_layers):
        h, d = f"{t}layers.{n}.", f"{m}decoder.layers.{n}."
        for hf, mc in (("norm1", "input_layernorm"), ("norm2", "pre_mlp_layernorm")):
            for p in ("weight", "bias"):
                sd[f"{d}{mc}.{p}"] = get(f"{h}{hf}.{p}")
        q, k, v = (get(f"{h}attn.{x}_proj.weight") for x in "qkv")
        if q.dim() != 2 or not (q.shape == k.shape == v.shape) or q.shape[0] % num_heads:
            raise ValueError(
                f"{h}attn: q / k / v_proj weights {tuple(q.shape)} / {tuple(k.shape)} / {tuple(v.shape)} "
                f"do not split into {num_heads} equal heads"
            )
        hidden = q.shape[1]
        if hidden_size is not None and (q.shape[0] != hidden_size or hidden != hidden_size):
            raise ValueError(
                f"{h}attn: q_proj weight {tuple(q.shape)} does not match the vision config's "
                f"hidden_size {hidden_size} (expected ({hidden_size}, {hidden_size}))"
            )
        hd = q.shape[0] // num_heads
        sd[d + "self_attention.linear_qkv.weight"] = (
            torch.stack([x.reshape(num_heads, hd, hidden) for x in (q, k, v)], dim=1)
            .reshape(-1, hidden)
            .contiguous()
        )
        qb, kb, vb = (get(f"{h}attn.{x}_proj.bias") for x in "qkv")
        if not (qb.shape == kb.shape == vb.shape == (q.shape[0],)):
            raise ValueError(
                f"{h}attn: q / k / v_proj biases {tuple(qb.shape)} / {tuple(kb.shape)} / {tuple(vb.shape)} "
                f"do not match the {q.shape[0]} projection rows"
            )
        sd[d + "self_attention.linear_qkv.bias"] = (
            torch.stack([x.reshape(num_heads, hd) for x in (qb, kb, vb)], dim=1).reshape(-1).contiguous()
        )
        for p in ("weight", "bias"):
            sd[f"{d}self_attention.linear_proj.{p}"] = get(f"{h}attn.proj.{p}")
            sd[f"{d}mlp.linear_fc1.{p}"] = get(f"{h}mlp.fc1.{p}")
            sd[f"{d}mlp.linear_fc2.{p}"] = get(f"{h}mlp.fc2.{p}")
    pj = target + "vision_projection."
    sd[pj + "adapter_fc1.weight"] = get(prefix + "vision_adapter.fc1.weight")
    sd[pj + "adapter_fc2.weight"] = get(prefix + "vision_adapter.fc2.weight")
    sd[pj + "projection.weight"] = get(prefix + "vision_projection.weight")
    return sd
