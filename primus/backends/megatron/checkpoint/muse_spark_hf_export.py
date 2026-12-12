###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark: a Megatron torch_dist checkpoint back to a Hugging Face checkpoint.

The inverse of ``native_loader_muse_spark`` (HF -> Megatron): the model is built as the converter
builds it (TP = PP = EP = 1, from the source HF config, the same depth cut and vision choice),
the checkpoint (the converter's ``release`` or a training save, ``iter_NNNNNNN``) is loaded into
it with Megatron's ``dist_checkpointing``, and every converter mapping is inverted: the gated
QKV split back into ``q / gate / k / v_proj``, the experts stacked back into ``gate_up_proj`` /
``down_proj``, the vocabulary padding dropped, the vision QKV split back per head. Each tensor
gets the dtype it has in the source checkpoint, except the tensors the model holds in fp32 where the
source has 16 bits (the residual gates): those stay fp32, so the trained values are not rounded. The tensors the converter does not map (the
audio tower; the vision layers past a vision depth cut) are copied from the source, and so are
the config (cut to the exported depth), tokenizer, processor and chat template files.

``verify=True`` maps the exported checkpoint forward again with the converter's own mapping
(``iter_mcore_state_dict``) and requires every tensor to equal the loaded model's: an exact
round trip. Host memory: one model copy plus one decoder layer (as the converter).

    python -m primus.backends.megatron.checkpoint.muse_spark_hf_export \\
        --ckpt <megatron checkpoint dir> --hf-src <the source HF dir> --out <new HF dir> \\
        [--num-layers N] [--vision] [--verify]
"""

import argparse
import json
import os
import shutil
import struct
import time
from types import SimpleNamespace

import torch

from primus.backends.megatron.checkpoint import native_convert_common as common
from primus.backends.megatron.checkpoint import native_loader_muse_spark as ml
from primus.backends.megatron.checkpoint.muse_spark_vision_mapping import (
    vision_hf_prefix,
)

TRACKER = common.TRACKER_FILENAME


def checkpoint_iteration_dir(ckpt: str) -> str:
    """The directory holding the checkpoint's files: ``ckpt`` itself (an ``iter_*`` or
    ``release`` directory), else the one its tracker names."""
    tracker = os.path.join(ckpt, TRACKER)
    if not os.path.isfile(tracker):
        return ckpt
    it = open(tracker).read().strip()
    return os.path.join(ckpt, "release" if it == "release" else f"iter_{int(it):07d}")


def safetensors_dtypes(hf_dir: str) -> dict:
    """``{tensor name: torch dtype}`` of a HF checkpoint, from its safetensors headers."""
    names = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
    }
    index = os.path.join(hf_dir, "model.safetensors.index.json")
    files = (
        sorted(set(json.load(open(index))["weight_map"].values()))
        if os.path.isfile(index)
        else ["model.safetensors"]
    )
    out = {}
    for f in files:
        with open(os.path.join(hf_dir, f), "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            header = json.loads(h.read(n))
        for k, v in header.items():
            if k != "__metadata__":
                out[k] = names[v["dtype"]]
    return out


def split_gated_qkv(w, ng, q_rows, hd, hidden):
    """Megatron's gated ``linear_qkv`` (per KV group: q, gate, k, v rows) -> ``(q, g, k, v)``."""
    w = w.reshape(ng, 2 * q_rows + 2 * hd, hidden)
    q, g, k, v = torch.split(w, [q_rows, q_rows, hd, hd], dim=1)
    return tuple(x.reshape(-1, hidden).contiguous() for x in (q, g, k, v))


def split_vision_qkv(w, num_heads):
    """The vision ``linear_qkv`` weight ``[3H, hidden]`` or bias ``[3H]`` (per head: q, k, v)
    -> ``(q, k, v)``."""
    if w.dim() == 2:
        hidden = w.shape[1]
        w = w.reshape(num_heads, 3, -1, hidden)
        return tuple(w[:, i].reshape(-1, hidden).contiguous() for i in range(3))
    w = w.reshape(num_heads, 3, -1)
    return tuple(w[:, i].reshape(-1).contiguous() for i in range(3))


def vision_to_hf(sd, prefix, num_layers, num_heads, target="vision."):
    """The inverse of ``muse_spark_vision_mapping.map_vision_state_dict``: Megatron vision keys
    of ``sd`` -> ``{HF name: tensor}``."""
    t, m = prefix + "vision_tower.", target + "vision_model."
    out = {
        t + "patch_embedder.patch_embedding.weight": sd[m + "patch_embed.weight"],
        t + "patch_embedder.position_embedding_table.weight": sd[m + "position_embeddings.weight"],
    }
    for norm in ("ln_pre", "ln_post"):
        for p in ("weight", "bias"):
            out[f"{t}{norm}.{p}"] = sd[f"{m}{norm}.{p}"]
    for n in range(num_layers):
        h, d = f"{t}layers.{n}.", f"{m}decoder.layers.{n}."
        for hf, mc in (("norm1", "input_layernorm"), ("norm2", "pre_mlp_layernorm")):
            for p in ("weight", "bias"):
                out[f"{h}{hf}.{p}"] = sd[f"{d}{mc}.{p}"]
        for p in ("weight", "bias"):
            q, k, v = split_vision_qkv(sd[f"{d}self_attention.linear_qkv.{p}"], num_heads)
            out[f"{h}attn.q_proj.{p}"], out[f"{h}attn.k_proj.{p}"], out[f"{h}attn.v_proj.{p}"] = q, k, v
            out[f"{h}attn.proj.{p}"] = sd[f"{d}self_attention.linear_proj.{p}"]
            out[f"{h}mlp.fc1.{p}"] = sd[f"{d}mlp.linear_fc1.{p}"]
            out[f"{h}mlp.fc2.{p}"] = sd[f"{d}mlp.linear_fc2.{p}"]
    pj = target + "vision_projection."
    out[prefix + "vision_adapter.fc1.weight"] = sd[pj + "adapter_fc1.weight"]
    out[prefix + "vision_adapter.fc2.weight"] = sd[pj + "adapter_fc2.weight"]
    out[prefix + "vision_projection.weight"] = sd[pj + "projection.weight"]
    return out


def layer_to_hf(sd, L, prefix, margs, num_experts, fc1_key, fc2_key):
    """The inverse of one decoder layer of ``iter_mcore_state_dict``: ``{HF name: tensor}``."""
    nh, ng, hd, hidden = (
        margs.num_attention_heads,
        margs.num_query_groups,
        margs.kv_channels,
        margs.hidden_size,
    )
    q_rows = (nh // ng) * hd
    p, h = f"decoder.layers.{L}.", f"{prefix}layers.{L}."
    out = {}
    q, g, k, v = split_gated_qkv(sd[p + "self_attention.linear_qkv.weight"], ng, q_rows, hd, hidden)
    out.update(
        {
            h + "input_layernorm.weight": sd[p + "input_layernorm.weight"],
            h + "self_attn.q_proj.weight": q,
            h + "self_attn.gate_proj.weight": g,
            h + "self_attn.k_proj.weight": k,
            h + "self_attn.v_proj.weight": v,
            h + "self_attn.o_proj.weight": sd[p + "self_attention.linear_proj.weight"],
            h + "post_attention_residual_gate.gate": sd[p + "self_attn_bda.gate"],
            h + "pre_feedforward_layernorm.weight": sd[p + "pre_mlp_layernorm.weight"],
            h + "mlp.gate.weight": sd[p + "mlp.router.weight"],
            h + "mlp.gate.e_score_correction_bias": sd[p + "mlp.router.expert_bias"],
            h + "mlp.pre_expert_proj.weight": sd[p + "mlp.fc1_latent_proj.weight"],
            h + "mlp.pre_expert_norm.weight": sd[p + "mlp.pre_expert_norm.weight"],
            h + "mlp.experts.post_expert_norm.weight": sd[p + "mlp.post_expert_norm.weight"],
            h + "mlp.post_expert_proj.weight": sd[p + "mlp.fc2_latent_proj.weight"],
            h + "post_feedforward_layernorm.weight": sd[p + "mlp_bda.post_norm.weight"],
            h + "post_feedforward_residual_gate.gate": sd[p + "mlp_bda.gate"],
        }
    )
    out[h + "mlp.experts.gate_up_proj"] = torch.stack(
        [sd[fc1_key.format(p=p, e=e)] for e in range(num_experts)]
    )
    out[h + "mlp.experts.down_proj"] = torch.stack([sd[fc2_key.format(p=p, e=e)] for e in range(num_experts)])
    return out


def export_dtype(value, source_dtype):
    """The dtype a tensor is written in: the source checkpoint's, except that a tensor the model
    holds in fp32 where the source has a 16-bit float stays fp32 (the residual gates and router
    are trained in fp32, and HF computes them in fp32: ``_keep_in_fp32_modules_strict``), so the
    trained values are not rounded."""
    if value.dtype == torch.float32 and source_dtype in (torch.bfloat16, torch.float16):
        return torch.float32
    return source_dtype


def _save(tensors, path, dtypes):
    from safetensors.torch import save_file

    out = {}
    for k, v in tensors.items():
        if k not in dtypes:
            raise KeyError(f"{k}: not in the source checkpoint (the export would invent a tensor)")
        out[k] = v.detach().to(export_dtype(v, dtypes[k])).contiguous()
    save_file(out, path, metadata={"format": "pt"})
    return list(out)


def load_megatron_into(model, ckpt_dir, log=print):
    """Load the Megatron checkpoint in ``ckpt_dir`` (an iteration directory) into ``model``.
    Raises when a parameter other than ``_extra_state`` is left out."""
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.validation import StrictHandling

    with ml.unsplit_expert_fc1_save(model):
        sharded = {"model": model.sharded_state_dict()}
    # ASSUME_OK_UNEXPECTED (as training loads): the stricter modes read the full metadata first
    loaded = dist_checkpointing.load(sharded, ckpt_dir, strict=StrictHandling.ASSUME_OK_UNEXPECTED)
    missing, unexpected = model.load_state_dict(loaded["model"], strict=False)
    missing = [k for k in missing if "_extra_state" not in k]
    if missing:
        raise RuntimeError(f"{len(missing)} parameters not in {ckpt_dir}, e.g. {missing[:5]}")
    log(f"loaded {ckpt_dir} ({len(loaded['model'])} entries; unexpected {len(unexpected)})")


def export(
    ckpt, hf_src, out, *, num_layers=None, vision=True, vision_num_layers=None, verify=False, log=print
):
    """Write the Megatron checkpoint ``ckpt`` as a HF checkpoint ``out`` shaped as ``hf_src``
    (the source of the conversion). Returns the list of written tensor names."""
    common.ensure_megatron_on_path()
    conv = ml.MuseSparkConverter(
        log=log, num_layers=num_layers, vision=vision, vision_num_layers=vision_num_layers
    )
    cfg = common.read_hf_config(hf_src)
    fields = conv.fields(cfg)
    args = SimpleNamespace(
        hf_dir=hf_src,
        save_dir=out,
        dtype="bf16",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        seq_length=ml.DEFAULT_CONVERT_SEQ_LENGTH,
        moe_grouped_gemm=True,
    )
    margs = ml.build_margs(fields, args, cfg)
    margs = common.init_megatron_single_process(margs, conv.master_port + 1, log=log)
    model = ml.build_model(margs)
    t0 = time.monotonic()
    load_megatron_into(model, checkpoint_iteration_dir(ckpt), log)
    log(f"checkpoint loaded in {time.monotonic() - t0:.1f} s")
    sd = model.state_dict()

    src = common.SafetensorsStore(hf_src)
    dtypes = safetensors_dtypes(hf_src)
    prefix = ml.detect_hf_prefix(src.all_keys())
    vocab = ml.checkpoint_vocab(cfg)
    style = ml._detect_expert_key_style(model, margs.num_layers)
    if style == "grouped":
        fc1_key, fc2_key = "{p}mlp.experts.linear_fc1.weight{e}", "{p}mlp.experts.linear_fc2.weight{e}"
    else:
        fc1_key = "{p}mlp.experts.local_experts.{e}.linear_fc1.weight"
        fc2_key = "{p}mlp.experts.local_experts.{e}.linear_fc2.weight"

    os.makedirs(out, exist_ok=True)
    weight_map, written = {}, set()

    def put(tensors, name):
        for k in _save(tensors, os.path.join(out, name), dtypes):
            weight_map[k] = name
            written.add(k)

    top = {prefix + "embed_tokens.weight": sd["embedding.word_embeddings.weight"][:vocab]}
    top[prefix + "norm.weight"] = sd["decoder.final_layernorm.weight"]
    if margs.untie_embeddings_and_output_weights:
        top["lm_head.weight"] = sd["output_layer.weight"][:vocab]
    put(top, "model-embed-head.safetensors")
    vmodel = getattr(model, "vision", None)
    if vmodel is not None:
        vc = vmodel.config
        put(
            vision_to_hf(sd, vision_hf_prefix(prefix), vc.num_layers, vc.num_attention_heads),
            "model-vision.safetensors",
        )
    for L in range(margs.num_layers):
        put(
            layer_to_hf(sd, L, prefix, margs, fields["num_experts"], fc1_key, fc2_key),
            f"model-layer-{L:03d}.safetensors",
        )
        log(f"layer {L} exported")

    # the tensors the converter does not map: copied (the audio tower; vision layers past a cut)
    rest = {
        k: src.get(k, dtypes[k])
        for k in sorted(src.all_keys() - written)
        if ml.kept_by_depth_cut(k, prefix, margs.num_layers)  # text layers past the cut are left out
    }
    if rest:
        put(rest, "model-unmapped.safetensors")
        log(
            f"{len(rest)} source tensors the converter does not map copied: {sorted({k.split('.')[1] for k in rest})}"
        )
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {"exported_from": os.path.abspath(ckpt)}, "weight_map": weight_map}, f, indent=1
        )
    for f in os.listdir(hf_src):
        if f.endswith(".safetensors") or f == "model.safetensors.index.json" or f.startswith("."):
            continue
        s = os.path.join(hf_src, f)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(out, f))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(ml.cut_to_layers(cfg, margs.num_layers), f, indent=2)
    log(f"exported {len(written)} tensors to {out}")

    if verify:
        verify_round_trip(model, out, margs, fields, conv, log)
    return sorted(written)


def verify_round_trip(model, out, margs, fields, conv, log=print):
    """The exported checkpoint mapped forward with the converter's own mapping equals ``model``
    exactly, every tensor (raises otherwise)."""
    sd = model.state_dict()
    store = conv.open_store(out)
    n, bad = 0, []
    try:
        for chunk, _ in ml.iter_mcore_state_dict(model, store, margs, fields, log=lambda *a: None):
            for k, v in chunk.items():
                n += 1
                if not torch.equal(v.to(device=sd[k].device, dtype=sd[k].dtype), sd[k]):
                    bad.append(k)
    finally:
        store.close()
    if bad:
        raise RuntimeError(f"round trip differs in {len(bad)} of {n} tensors, e.g. {bad[:5]}")
    log(f"round trip exact: {n} tensors")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--ckpt", required=True, help="Megatron torch_dist checkpoint dir (with a tracker, or an iter_* dir)"
    )
    ap.add_argument("--hf-src", required=True, help="the HF checkpoint it was converted from")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--num-layers", type=int, default=None, help="the checkpoint's depth (a cut); default: all"
    )
    ap.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vision-num-layers", type=int, default=None)
    ap.add_argument("--verify", action="store_true", help="check the exact round trip after the export")
    a = ap.parse_args()
    export(
        a.ckpt,
        a.hf_src,
        a.out,
        num_layers=a.num_layers,
        vision=a.vision,
        vision_num_layers=a.vision_num_layers,
        verify=a.verify,
    )


if __name__ == "__main__":
    main()
