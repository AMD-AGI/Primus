###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shared helpers of the Ergo CPU tests: a tiny random Ergo checkpoint in the released
(training-framework) layout, and a CPU build of the Megatron ``ErgoModel`` through the converter."""

import json
import os
from types import SimpleNamespace

import torch

TINY = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "first_dense_intermediate_size": 96,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "head_dim": 16,
    "hidden_size": 64,
    "intermediate_size": 32,
    "local_attention_window": 8,
    "max_position_embeddings": 4096,
    "moe_expert_output_rms_norm": True,
    "moe_intermediate_size": 32,
    "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek",
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 4,
    "num_dense_blocks": 1,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "shared_intermediate_size": 48,
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
    "vocab_size": 256,
}


def released_layout(cfg, seed=0):
    """A random state dict in the released checkpoint's names and layouts (fp32)."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape, scale=0.05):
        return torch.randn(*shape, generator=g) * scale

    def norm(*shape):
        return 1.0 + 0.3 * torch.randn(*shape, generator=g)

    H, nh, kv, hd = (
        cfg["hidden_size"],
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
        cfg["head_dim"],
    )
    E, I, S, D = (
        cfg["num_experts"],
        cfg["moe_intermediate_size"],
        cfg["shared_intermediate_size"],
        cfg["first_dense_intermediate_size"],
    )
    V = cfg["vocab_size"]
    sd = {"tok_embeddings.weight": r(V, H, scale=1.0), "norm.weight": norm(H), "output.weight": r(V, H)}
    for L in range(cfg["num_hidden_layers"]):
        p = f"layers.{L}."
        sd[p + "attention.wqkv.weight"] = r((nh + 2 * kv) * hd, H, scale=0.2)
        sd[p + "attention.wo.weight"] = r(H, nh * hd, scale=0.2)
        sd[p + "attention.q_norm.weight"] = norm(hd)
        sd[p + "attention.k_norm.weight"] = norm(hd)
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            sd[p + n + ".weight"] = norm(H)
        sd[p + "post_attention_residual.scale"] = r(H, scale=2.0)
        sd[p + "post_ffn_residual.scale"] = r(H, scale=2.0)
        f = p + "feed_forward."
        if L < cfg["num_dense_blocks"]:
            sd[f + "up.weight"] = r(D, H, scale=0.2)
            sd[f + "down.weight"] = r(H, D, scale=0.2)
        else:
            sd[f + "gate_kernel"] = r(H, E, scale=0.3)
            sd[f + "router_bias"] = r(E, scale=0.1)
            sd[f + "up_proj"] = r(E, H, I, scale=0.2)
            sd[f + "down_proj"] = r(E, I, H, scale=0.2)
            sd[f + "expert_output_norm.scale"] = norm(E, H)
            sd[f + "shared_up_proj"] = r(H, S, scale=0.2)
            sd[f + "shared_down_proj"] = r(S, H, scale=0.2)
            sd[f + "shared_expert_output_norm.scale"] = norm(H)
    return sd


def write_checkpoint(path, cfg=TINY, seed=0):
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    sd = released_layout(cfg, seed)
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg, f)
    return sd


def cpu_megatron():
    """A one-rank gloo world and Megatron's model-parallel state, on the CPU."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29731")
    from megatron.core import parallel_state as ps

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    if not ps.model_parallel_is_initialized():
        ps.initialize_model_parallel(1, 1)
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    try:
        model_parallel_cuda_manual_seed(0)
    except Exception:  # noqa: BLE001 - no CUDA RNG tracker on the CPU
        pass


def build_cpu_model(hf_dir, monkeypatch, num_layers=None, params_dtype=torch.float32):
    """The Megatron ErgoModel for the checkpoint at ``hf_dir``, built on the CPU (local spec
    provider, sequential experts) from the converter's fields, with the weights mapped in."""
    import megatron.core.fusions.fused_softmax as fused_softmax
    import megatron.core.transformer.moe.router as router_mod
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.transformer.spec_utils import import_module  # noqa: F401
    from megatron.training.arguments import core_transformer_config_from_args

    from primus.backends.megatron.checkpoint import native_convert_common as common
    from primus.backends.megatron.checkpoint import native_loader_ergo as conv
    from primus.backends.megatron.core.models.ergo import ergo_layer_specs, ergo_model
    from primus.backends.megatron.core.models.ergo.ergo_transformer_config import (
        ErgoTransformerConfig,
    )

    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    # Megatron's unfused masks are built on "cuda"; the same masks on the CPU
    monkeypatch.setattr(
        fused_softmax, "get_default_causal_mask", lambda sq: torch.triu(torch.ones(sq, sq), diagonal=1).bool()
    )

    def _window_mask(sq, skv, window_size):
        m = torch.ones(sq, skv, dtype=torch.bool)
        mu = torch.triu(m, diagonal=skv - sq - window_size[0])
        return ~torch.tril(mu, diagonal=skv - sq + window_size[1])

    monkeypatch.setattr(fused_softmax, "get_sliding_window_causal_mask", _window_mask)
    import contextlib

    from megatron.core.tensor_parallel import random as tp_random

    class _NoRngTracker:
        def fork(self, *a, **k):
            return contextlib.nullcontext()

    from megatron.core import tensor_parallel

    monkeypatch.setattr(tp_random, "get_cuda_rng_tracker", lambda *a, **k: _NoRngTracker())
    monkeypatch.setattr(tensor_parallel, "get_cuda_rng_tracker", lambda *a, **k: _NoRngTracker())
    monkeypatch.setattr(ergo_layer_specs, "_spec_provider", LocalSpecProvider)
    cpu_megatron()
    cfg = common.read_hf_config(hf_dir)
    fields = conv.derive_megatron_fields(cfg)
    if num_layers is not None:
        fields["num_layers"] = num_layers
    args = SimpleNamespace(
        hf_dir=hf_dir,
        save_dir="/tmp/unused",
        dtype="fp32",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        seq_length=64,
        make_vocab_size_divisible_by=128,
    )
    margs = conv.build_margs(fields, args)
    margs.params_dtype = params_dtype
    margs.moe_token_dispatcher_type = "allgather"  # the alltoall dispatcher creates CUDA streams
    margs.padded_vocab_size = margs.padded_vocab_size or fields["vocab_size"]
    config = core_transformer_config_from_args(margs, config_class=ErgoTransformerConfig)
    model = ergo_model.ErgoModel(
        config=config,
        transformer_layer_spec=ergo_layer_specs.get_ergo_decoder_block_spec(config),
        vocab_size=margs.padded_vocab_size,
        max_sequence_length=margs.max_position_embeddings,
        pre_process=True,
        post_process=True,
        share_embeddings_and_output_weights=False,
        position_embedding_type="rope",
        rotary_base=margs.rotary_base,
    )
    store = common.SafetensorsStore(hf_dir)
    sd, consumed = conv.build_mcore_state_dict(model, store, margs, fields, lambda *a: None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "_extra_state" not in k]
    del router_mod
    return model, margs, fields, store, consumed, missing, unexpected


def hf_reference(hf_dir):
    """transformers' ErgoForCausalLM on the checkpoint at ``hf_dir`` (fp32, eager), or None
    when the installed transformers has no Ergo."""
    try:
        from transformers import AutoModelForCausalLM
        from transformers.models.ergo import modeling_ergo  # noqa: F401
    except ImportError:
        return None
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32, attn_implementation="eager")
    if hasattr(model, "set_experts_implementation"):
        try:
            model.set_experts_implementation("eager")
        except Exception:  # noqa: BLE001
            pass
    return model.eval()
