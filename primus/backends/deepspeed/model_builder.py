###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Hugging Face model construction + FLOPs accounting for the DeepSpeed backend."""

from __future__ import annotations

import copy
from typing import Any, Dict, List

# HF activation names whose MLP is a gated (SwiGLU-style) block in every
# Llama-family architecture: gate_proj + up_proj -> down_proj.
_GATED_ACTS = ("silu", "swish", "gelu", "gelu_new", "gelu_pytorch_tanh", "relu")


def _get(cfg: Any, *names: str, default=None):
    for n in names:
        v = getattr(cfg, n, None)
        if v is not None:
            return v
    return default


def build_hf_config(args: Any):
    """AutoConfig from ``hf_model_name_or_path`` (config only, no weights) or ``hf_config``."""
    from transformers import AutoConfig

    overrides: Dict[str, Any] = copy.deepcopy(getattr(args, "hf_config", None) or {})
    name = getattr(args, "hf_model_name_or_path", None)
    if name:
        overrides.pop("model_type", None)
        cfg = AutoConfig.from_pretrained(name, **overrides)
    else:
        model_type = overrides.pop("model_type")
        cfg = AutoConfig.for_model(model_type, **overrides)

    init_std = getattr(args, "init_method_std", None)
    if init_std is not None:
        cfg.initializer_range = float(init_std)
    cfg.use_cache = False
    return cfg


def build_hf_model(cfg: Any, args: Any, device: Any, ds_config: Dict[str, Any]):
    """Instantiate a randomly-initialised causal LM directly on ``device``.

    ZeRO-3 builds under ``deepspeed.zero.Init`` so parameters are partitioned as
    they are created (the full model never has to fit on one GPU).
    """
    import contextlib

    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if getattr(args, "bf16", True) else (
        torch.float16 if getattr(args, "fp16", False) else torch.float32
    )
    kwargs: Dict[str, Any] = {"dtype": dtype}
    if getattr(args, "attn_implementation", None):
        if args.attn_implementation == "primus_turbo":
            from primus.backends.deepspeed.turbo_attention import register_turbo_attention

            register_turbo_attention()
        kwargs["attn_implementation"] = args.attn_implementation
    if getattr(args, "experts_implementation", None) and _is_moe(cfg):
        kwargs["experts_implementation"] = args.experts_implementation

    if getattr(args, "hf_load_pretrained_weights", False):
        model = _load_pretrained(cfg, args, device, kwargs)
    else:
        if int(args.zero_stage) == 3:
            import deepspeed

            ctx = deepspeed.zero.Init(config_dict_or_path=ds_config, dtype=dtype)
        else:
            ctx = contextlib.nullcontext()
        with ctx, torch.device(device):
            model = AutoModelForCausalLM.from_config(cfg, **kwargs)

    if getattr(args, "recompute_activations", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    return model


def resize_vocab_like_megatron(t: Any, rows: int) -> Any:
    """Trim or pad the vocab dim (dim 0) to ``rows`` the way Primus' HF->Megatron converter does
    (``native_convert_common.pad_vocab``): trimming keeps the first rows (every real token; only HF
    pad rows go), padding replicates the last row."""
    import torch

    v = t.shape[0]
    if v == rows:
        return t
    if v > rows:
        return t[:rows].contiguous()
    return torch.cat([t, t[-1:].expand(rows - v, -1)], dim=0).contiguous()


def check_vocab_covers_tokenizer(name: str, rows: int) -> None:
    """Refuse a vocabulary smaller than the checkpoint's tokenizer: trimming would drop rows of real
    tokens (``resize_vocab_like_megatron`` keeps the first ``rows``), and the model would then index
    past the embedding on those ids. Warns if the checkpoint ships no loadable tokenizer."""
    import os
    import warnings

    tok_files = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model")
    if os.path.isdir(name) and not any(os.path.exists(os.path.join(name, f)) for f in tok_files):
        # transformers would build an empty tokenizer from config.json alone and the check would pass vacuously
        warnings.warn(f"hf_load_pretrained_weights: cannot load the tokenizer of {name} to check "
                      f"vocab_size={rows} against it (no tokenizer files)")
        return
    try:
        from transformers import AutoTokenizer

        n = len(AutoTokenizer.from_pretrained(name))
    except Exception as e:  # noqa: BLE001 - any failure means "cannot verify"
        warnings.warn(f"hf_load_pretrained_weights: cannot load the tokenizer of {name} to check "
                      f"vocab_size={rows} against it ({type(e).__name__}: {e})")
        return
    if rows < n:
        raise ValueError(f"vocab_size={rows} is smaller than the tokenizer of {name} ({n} tokens); "
                         f"trimming the embedding would drop real tokens")


def hf_checkpoint_revision(name: str) -> str | None:
    """Commit hash of an HF checkpoint, for run provenance: from a hub-cache snapshot path, from the
    ``.cache/huggingface/download`` metadata a ``hf download --local-dir`` leaves, or from the hub
    cache for a repo id. None if unknown (e.g. a checkpoint saved locally with save_pretrained)."""
    import os

    if os.path.isdir(name):
        parts = os.path.normpath(os.path.abspath(name)).split(os.sep)
        if len(parts) >= 2 and parts[-2] == "snapshots":
            return parts[-1]
        meta = os.path.join(name, ".cache", "huggingface", "download", "config.json.metadata")
        try:
            with open(meta) as f:
                rev = f.readline().strip()
            return rev or None
        except OSError:
            return None
    try:
        from transformers import AutoConfig

        return getattr(AutoConfig.from_pretrained(name), "_commit_hash", None)
    except Exception:  # noqa: BLE001 - provenance only
        return None


def _load_pretrained(cfg: Any, args: Any, device: Any, kwargs: Dict[str, Any]):
    """Load the HF checkpoint at ``hf_model_name_or_path`` (weights included), then trim/pad the
    vocabulary to ``cfg.vocab_size`` like Megatron does, so both backends compute the same logits.

    AutoEP copies the loaded router and expert weights into its EP-sharded layers inside
    ``deepspeed.initialize``. Each rank loads the full checkpoint first (ZeRO-3 is not supported here).
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    name = args.hf_model_name_or_path
    ckpt_cfg = AutoConfig.from_pretrained(name)
    load_cfg = AutoConfig.from_pretrained(name)
    # Everything except the vocab size comes from the run's config (attention impl, use_cache, ...).
    for k, v in cfg.to_dict().items():
        if k not in ("vocab_size", "architectures", "_name_or_path", "transformers_version"):
            setattr(load_cfg, k, v)
    load_cfg.vocab_size = ckpt_cfg.vocab_size
    model = AutoModelForCausalLM.from_pretrained(name, config=load_cfg, low_cpu_mem_usage=True, **kwargs)

    rows = int(cfg.vocab_size)
    check_vocab_covers_tokenizer(name, rows)
    if rows != int(ckpt_cfg.vocab_size):
        emb = model.get_input_embeddings()
        new_emb = torch.nn.Embedding(rows, emb.weight.shape[1], dtype=emb.weight.dtype)
        new_emb.weight.data = resize_vocab_like_megatron(emb.weight.data, rows)
        model.set_input_embeddings(new_emb)
        head = model.get_output_embeddings()
        if head is not None and head.weight is not emb.weight:
            new_head = torch.nn.Linear(head.weight.shape[1], rows, bias=False, dtype=head.weight.dtype)
            new_head.weight.data = resize_vocab_like_megatron(head.weight.data, rows)
            model.set_output_embeddings(new_head)
        model.config.vocab_size = rows
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()
    return model.to(device)


def weight_decay_param_groups(model: Any, weight_decay: float) -> List[Dict[str, Any]]:
    """Megatron convention: no weight decay on biases and 1-D params (norms)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Under ZeRO-3 params are partitioned (flattened); ds_shape keeps the real shape.
        shape = getattr(p, "ds_shape", p.shape)
        if name.endswith(".bias") or len(shape) == 1:
            no_decay.append(p)
        else:
            decay.append(p)
    # Named groups: DeepSpeed's MoE/AutoEP optimizer split
    # (deepspeed.moe.utils.split_params_into_different_moe_groups_for_optimizer)
    # keys expert sub-groups by param_group["name"].
    groups = [{"name": "decay", "params": decay, "weight_decay": float(weight_decay)}]
    if no_decay:
        groups.append({"name": "no_decay", "params": no_decay, "weight_decay": 0.0})
    return groups


# --------------------------------------------------------------------------- #
# FLOPs
# --------------------------------------------------------------------------- #


def _is_moe(cfg: Any) -> bool:
    return bool(_get(cfg, "num_experts", "num_local_experts", "n_routed_experts", default=0))


def _moe_layer_pattern(cfg: Any, num_layers: int) -> List[int]:
    if not _is_moe(cfg):
        return [0] * num_layers
    # DeepSeek style: first k layers dense.
    first_k_dense = _get(cfg, "first_k_dense_replace", default=0) or 0
    # Qwen-MoE style: every `decoder_sparse_step`-th layer is sparse unless listed in mlp_only_layers.
    step = _get(cfg, "decoder_sparse_step", default=1) or 1
    mlp_only = set(_get(cfg, "mlp_only_layers", default=[]) or [])
    return [
        0 if (i < first_k_dense or i in mlp_only or (i + 1) % step != 0) else 1 for i in range(num_layers)
    ]


def num_floating_point_operations(cfg: Any, batch_size: int, seq_length: int) -> float:
    """Training FLOPs (fwd + bwd) for one batch, ported from Megatron-LM's
    ``num_floating_point_operations`` (standard transformer path: MHA/GQA,
    dense or MoE gated MLPs, shared experts, untied-or-tied logit layer).

    Using the same formula as the Megatron backend keeps ``TFLOP/s/GPU``
    directly comparable between the two backends for the same model.
    """
    hidden = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    num_heads = int(cfg.num_attention_heads)
    num_kv = int(_get(cfg, "num_key_value_heads", default=num_heads))
    head_dim = int(_get(cfg, "head_dim", default=hidden // num_heads))
    vocab = int(cfg.vocab_size)
    ffn = int(_get(cfg, "intermediate_size", default=4 * hidden))
    moe_ffn = int(_get(cfg, "moe_intermediate_size", default=ffn))
    topk = int(_get(cfg, "num_experts_per_tok", "moe_topk", default=0) or 0)
    shared_ffn = _get(cfg, "shared_expert_intermediate_size", default=None)
    if shared_ffn is None:
        n_shared = _get(cfg, "n_shared_experts", default=0) or 0
        shared_ffn = n_shared * moe_ffn
    gated = str(_get(cfg, "hidden_act", "hidden_activation", default="silu")) in _GATED_ACTS

    pattern = _moe_layer_pattern(cfg, num_layers)
    num_moe = sum(pattern)
    num_dense = num_layers - num_moe

    fwd_bwd, fma = 3, 2
    ffn_exp = 3 if gated else 2

    q_size = head_dim * num_heads
    kv_size = head_dim * num_kv
    attn_linear = fwd_bwd * fma * (hidden * (q_size + 2 * kv_size) + q_size * hidden)
    attn_core = fwd_bwd * fma * q_size / 2 * 2  # causal half, QK^T and (QK^T)V

    tokens = batch_size * seq_length
    per_token = (
        fwd_bwd
        * fma
        * hidden
        * (
            ffn * ffn_exp * num_dense
            + moe_ffn * topk * ffn_exp * num_moe
            + shared_ffn * ffn_exp * num_moe
        )
        + attn_linear * num_layers
        + fwd_bwd * fma * hidden * vocab
    )
    return tokens * per_token + batch_size * seq_length**2 * attn_core * num_layers


def count_parameters(cfg: Any) -> Dict[str, float]:
    """Total / active parameter counts (billions) from the config, for logging."""
    hidden = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    num_heads = int(cfg.num_attention_heads)
    num_kv = int(_get(cfg, "num_key_value_heads", default=num_heads))
    head_dim = int(_get(cfg, "head_dim", default=hidden // num_heads))
    vocab = int(cfg.vocab_size)
    ffn = int(_get(cfg, "intermediate_size", default=4 * hidden))
    moe_ffn = int(_get(cfg, "moe_intermediate_size", default=ffn))
    n_exp = int(_get(cfg, "num_experts", "num_local_experts", "n_routed_experts", default=0) or 0)
    topk = int(_get(cfg, "num_experts_per_tok", default=0) or 0)
    gated = str(_get(cfg, "hidden_act", default="silu")) in _GATED_ACTS
    mats = 3 if gated else 2

    attn = hidden * (head_dim * num_heads + 2 * head_dim * num_kv) + head_dim * num_heads * hidden
    pattern = _moe_layer_pattern(cfg, num_layers)
    num_moe = sum(pattern)
    dense_mlp = mats * hidden * ffn
    expert = mats * hidden * moe_ffn
    router = hidden * n_exp
    emb = vocab * hidden * (1 if getattr(cfg, "tie_word_embeddings", False) else 2)

    total = num_layers * attn + (num_layers - num_moe) * dense_mlp + num_moe * (n_exp * expert + router) + emb
    active = num_layers * attn + (num_layers - num_moe) * dense_mlp + num_moe * (topk * expert + router) + emb
    return {"total_b": total / 1e9, "active_b": active / 1e9}
