###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Native (bridge-free) HF -> Megatron-Core converter for Amazon Ergo (``ergo``).

The checkpoint is in Ergo's training-framework layout (``tok_embeddings``,
``layers.N.attention.wqkv``, ``feed_forward.*``, ``output``), the same names transformers'
conversion mapping ``ergo`` renames. The model is :class:`ErgoModel` (``model_type: ergo``),
built with Primus's model provider. The mapping, per layer N (``p`` = ``decoder.layers.N.``):

==========================================  =================================================
checkpoint                                  Megatron
==========================================  =================================================
attention_norm.weight                       p.input_layernorm.weight
attention.wqkv.weight ([q; k; v] blocks)    p.self_attention.linear_qkv.weight (per KV group:
                                            its q heads, then k, then v)
attention.wo.weight                         p.self_attention.linear_proj.weight
attention.q_norm / k_norm.weight            p.self_attention.q_layernorm / k_layernorm.weight
post_attention_norm.weight                  p.self_attn_bda.post_norm.weight
post_attention_residual.scale               p.self_attn_bda.weight
ffn_norm.weight                             p.pre_mlp_layernorm.weight
post_ffn_norm.weight                        p.mlp_bda.post_norm.weight
post_ffn_residual.scale                     p.mlp_bda.weight
feed_forward.up / down.weight (dense)       p.mlp.linear_fc1 / linear_fc2.weight
feed_forward.gate_kernel [H, E]             p.mlp.router.weight (transposed)
feed_forward.router_bias                    p.mlp.router.expert_bias
feed_forward.up_proj [E, H, I]              p.mlp.experts ... linear_fc1 weight of expert e (up_proj[e].T)
feed_forward.down_proj [E, I, H]            p.mlp.experts ... linear_fc2 weight of expert e (down_proj[e].T)
feed_forward.expert_output_norm.scale       p.mlp.experts.post_expert_norm.weight
feed_forward.shared_up/down_proj (in, out)  p.mlp.shared_experts.linear_fc1 / linear_fc2.weight (transposed)
feed_forward.shared_expert_output_norm      p.mlp.shared_experts.output_norm.weight
==========================================  =================================================

plus ``tok_embeddings`` -> ``embedding.word_embeddings``, ``norm`` -> ``decoder.final_layernorm``
and ``output`` -> ``output_layer``. The fp32 tensors of the checkpoint (embedding, norms, residual
gates, router bias, per-expert norms) stay fp32 in the model.

The mapping is streamed: each layer's tensors are copied into the built model and freed before
the next layer is read (host RAM holds one model plus one layer), and the routed experts are read
in the checkpoint's dtype and transposed one expert at a time. The model is built at
TP = PP = EP = 1 on one rank and saved in ``torch_dist`` (Megatron reshards it on load).
"""

import argparse
import time
from types import SimpleNamespace

import torch

from primus.backends.megatron.checkpoint import native_convert_common as common

MODEL_TYPE = "ergo"
CONVERT_ITERATION = 1


def derive_megatron_fields(cfg):
    """Megatron arg values for an Ergo ``config.json`` (refuses what the port does not support)."""
    heads = cfg["num_attention_heads"]
    hidden = cfg["hidden_size"]
    head_dim = cfg.get("head_dim") or hidden // heads
    if head_dim != hidden // heads:
        raise ValueError(f"Ergo uses head_dim = hidden_size / heads; config has head_dim={head_dim}")
    if cfg.get("global_attention_scale") is not None:
        raise ValueError("Ergo: global_attention_scale is not supported by this port")
    if int(cfg.get("moe_latent_size") or 0):
        raise ValueError("Ergo: moe_latent_size > 0 (latent MoE) is not supported by this port")
    if cfg.get("moe_routing_method", "sigmoid_topk") != "sigmoid_topk":
        raise ValueError(f"Ergo: moe_routing_method {cfg.get('moe_routing_method')!r} is not supported")
    if not cfg.get("moe_expert_output_rms_norm", True):
        raise ValueError("Ergo: moe_expert_output_rms_norm false is not supported by this port")
    rope = cfg.get("rope_scaling") or {}
    if rope and rope.get("rope_type", rope.get("type")) not in (None, "default"):
        raise ValueError(f"Ergo: rope scaling {rope} is not supported")
    experts = int(cfg.get("num_experts") or 0)
    return dict(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_layers=cfg["num_hidden_layers"],
        max_position_embeddings=cfg["max_position_embeddings"],
        norm_epsilon=cfg.get("rms_norm_eps", 1e-12),
        rotary_base=cfg.get("rope_theta", 1e6),
        untie_embeddings_and_output_weights=not cfg.get("tie_word_embeddings", False),
        ffn_hidden_size=cfg.get("moe_intermediate_size") or cfg["intermediate_size"],
        num_query_groups=cfg.get("num_key_value_heads", heads),
        kv_channels=head_dim,
        add_qkv_bias=False,
        num_experts=experts or None,
        moe_router_topk=cfg.get("num_experts_per_tok", 8),
        moe_ffn_hidden_size=cfg.get("moe_intermediate_size") or cfg["intermediate_size"],
        moe_shared_expert_intermediate_size=cfg.get("shared_intermediate_size"),
        moe_router_topk_scaling_factor=float(cfg.get("moe_routed_scaling_factor", 8**0.5)),
        ergo_dense_ffn_hidden_size=cfg.get("first_dense_intermediate_size", 32768),
        ergo_first_k_dense_layers=cfg.get("num_dense_blocks", 1),
        ergo_global_attention_every_n_layers=cfg.get("global_attention_every_n_layers", 4),
        ergo_sliding_window=cfg.get("local_attention_window", cfg.get("sliding_window", 512)),
        vocab_size=cfg["vocab_size"],
    )


_ERGO_KEYS = (
    "ergo_dense_ffn_hidden_size",
    "ergo_first_k_dense_layers",
    "ergo_global_attention_every_n_layers",
    "ergo_sliding_window",
)


def build_margs(cfg_fields, args):
    """Megatron args for a single-process (TP = PP = EP = 1) build of the Ergo model."""
    from megatron.training.arguments import add_megatron_arguments, validate_args

    p = argparse.ArgumentParser(allow_abbrev=False)
    p = add_megatron_arguments(p)
    m = p.parse_args([])

    m.model_type = MODEL_TYPE
    m.hidden_size = cfg_fields["hidden_size"]
    m.num_attention_heads = cfg_fields["num_attention_heads"]
    m.num_layers = cfg_fields["num_layers"]
    m.norm_epsilon = cfg_fields["norm_epsilon"]
    # the TransformerConfig field (Megatron's --norm-epsilon); norm_epsilon alone is not read
    m.layernorm_epsilon = cfg_fields["norm_epsilon"]
    m.ffn_hidden_size = cfg_fields["ffn_hidden_size"]
    m.untie_embeddings_and_output_weights = cfg_fields["untie_embeddings_and_output_weights"]
    m.max_position_embeddings = max(int(cfg_fields["max_position_embeddings"]), int(args.seq_length))
    m.seq_length = args.seq_length

    m.group_query_attention = True
    m.num_query_groups = cfg_fields["num_query_groups"]
    m.kv_channels = cfg_fields["kv_channels"]
    m.qk_layernorm = True
    m.add_qkv_bias = False
    m.add_bias_linear = False
    m.position_embedding_type = "rope"
    m.rotary_base = cfg_fields["rotary_base"]
    m.rotary_percent = 1.0
    m.rotary_interleaved = True
    m.apply_rope_fusion = False
    m.normalization = "RMSNorm"
    m.hidden_dropout = 0.0
    m.attention_dropout = 0.0
    # The checkpoint names no hidden_act; ErgoTransformerConfig sets the non-gated ReLU^2.
    m.swiglu = True
    m.fp32_residual_connection = args.dtype != "fp32"

    n_exp = cfg_fields.get("num_experts")
    m.num_experts = n_exp
    if n_exp:
        m.moe_router_topk = cfg_fields["moe_router_topk"]
        m.moe_ffn_hidden_size = cfg_fields["moe_ffn_hidden_size"]
        m.moe_shared_expert_intermediate_size = cfg_fields["moe_shared_expert_intermediate_size"]
        m.moe_router_score_function = "sigmoid"
        m.moe_router_enable_expert_bias = True
        m.moe_router_bias_update_rate = 0.0
        m.moe_router_pre_softmax = False
        m.moe_router_topk_scaling_factor = cfg_fields["moe_router_topk_scaling_factor"]
        m.moe_router_load_balancing_type = "none"
        m.moe_aux_loss_coeff = 0.0
        m.moe_router_dtype = "fp32"
        m.moe_token_dispatcher_type = "alltoall"
        # convert() saves grouped-GEMM experts (the training layout); without the arg (the
        # logprob-parity harness) SequentialMLP experts keep exact fp32 math.
        m.moe_grouped_gemm = bool(getattr(args, "moe_grouped_gemm", False))
        m.moe_permute_fusion = False
    for k in _ERGO_KEYS:
        setattr(m, k, cfg_fields[k])

    # The checkpoint's vocab_size sizes the rows (no tokenizer-driven padding): 262144 is a
    # multiple of 128 (and of 128 x TP for TP up to 2048), so training builds the same rows.
    m.vocab_size = cfg_fields["vocab_size"]
    m.make_vocab_size_divisible_by = args.make_vocab_size_divisible_by
    multiple = int(m.make_vocab_size_divisible_by)
    m.padded_vocab_size = -(-int(m.vocab_size) // multiple) * multiple
    m.tokenizer_type = "HuggingFaceTokenizer"
    m.tokenizer_model = args.hf_dir
    m.trust_remote_code = False

    m.micro_batch_size = 1
    m.global_batch_size = 1
    m.train_iters = 1
    m.tensor_model_parallel_size = 1
    m.pipeline_model_parallel_size = 1
    m.expert_model_parallel_size = 1
    m.expert_tensor_parallel_size = 1
    m.context_parallel_size = 1
    m.sequence_parallel = False
    m.world_size = 1
    m.rank = 0
    if args.dtype == "bf16":
        m.bf16 = True
        m.params_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        m.fp16 = True
        m.params_dtype = torch.float16
    else:
        m.params_dtype = torch.float32
    m.use_cpu_initialization = True
    m.perform_initialization = False
    m.transformer_impl = "transformer_engine"
    m.gradient_accumulation_fusion = False
    m.async_tensor_model_parallel_allreduce = False
    m.bias_gelu_fusion = False
    m.bias_swiglu_fusion = False
    m.masked_softmax_fusion = False
    m.bias_dropout_fusion = False
    m.apply_query_key_layer_scaling = False

    m.save = args.save_dir
    m.ckpt_format = getattr(args, "ckpt_format", common.DEFAULT_CKPT_FORMAT)
    m.no_save_optim = True
    m.no_save_rng = True
    m.no_load_optim = True
    m.no_load_rng = True
    m.save_interval = 1
    m.async_save = False
    m.ckpt_assume_constant_structure = False
    m.iteration = CONVERT_ITERATION

    m = validate_args(m)
    m.layernorm_epsilon = cfg_fields["norm_epsilon"]
    for k in _ERGO_KEYS:
        setattr(m, k, cfg_fields[k])
    m.iteration = CONVERT_ITERATION
    return m


def build_model(margs):
    """:class:`ErgoModel` from Primus's model provider (``model_type: ergo``); the fp32 parameters
    stay fp32 through ``.to(params_dtype)``."""
    return common.build_mcore_gpt_model(margs, family=MODEL_TYPE)


# ---------------------------------------------------------------------------
# HF -> mcore weight mapping (streamed, one layer at a time)
# ---------------------------------------------------------------------------
def _raw(store, name):
    """A checkpoint tensor in its stored dtype (no fp32 copy of a 17 GB expert stack)."""
    handle = getattr(store, "_handle", None)
    files = getattr(store, "_name_to_file", None)
    single = getattr(store, "_single", None)
    if callable(handle) and (files or single):
        return handle(single or files[name]).get_tensor(name)
    return store.get(name, torch.bfloat16)


def _expert_key_style(keys, num_layers):
    for L in range(num_layers):
        p = f"decoder.layers.{L}.mlp.experts."
        if p + "linear_fc1.weight0" in keys:
            return "grouped"
        if p + "local_experts.0.linear_fc1.weight" in keys:
            return "sequential"
    return None


def iter_mcore_state_dict(model, store, margs, cfg_fields, log):
    """Yield ``(chunk, consumed)``: the non-layer tensors first, then one chunk per decoder layer.
    A chunk maps mcore keys to tensors (views of the checkpoint's where possible)."""
    nh, ng, hd, hidden = (
        margs.num_attention_heads,
        margs.num_query_groups,
        margs.kv_channels,
        margs.hidden_size,
    )
    if nh % ng:
        raise ValueError(f"num_attention_heads={nh} is not a multiple of num_query_groups={ng}")
    keys = set(model.state_dict().keys())
    padded_vocab = model.state_dict()["embedding.word_embeddings.weight"].shape[0]
    num_experts = int(cfg_fields.get("num_experts") or 0)
    first_dense = int(cfg_fields["ergo_first_k_dense_layers"]) if num_experts else margs.num_layers
    style = (
        _expert_key_style(keys, margs.num_layers) if num_experts and margs.num_layers > first_dense else None
    )
    if num_experts and margs.num_layers > first_dense and style is None:
        raise RuntimeError("could not detect the MoE expert key layout on the built model")
    consumed = set()

    def get(name):
        consumed.add(name)
        return _raw(store, name)

    sd = {
        "embedding.word_embeddings.weight": common.pad_vocab(get("tok_embeddings.weight"), padded_vocab),
        "decoder.final_layernorm.weight": get("norm.weight"),
    }
    if margs.untie_embeddings_and_output_weights:
        sd["output_layer.weight"] = common.pad_vocab(get("output.weight"), padded_vocab)
    yield sd, consumed

    q_rows = (nh // ng) * hd
    for L in range(margs.num_layers):
        t0 = time.monotonic()
        p, h = f"decoder.layers.{L}.", f"layers.{L}."
        sd = {}
        wqkv = get(h + "attention.wqkv.weight")
        if wqkv.shape[0] != (nh + 2 * ng) * hd:
            raise ValueError(
                f"{h}attention.wqkv.weight has {wqkv.shape[0]} rows, expected {(nh + 2 * ng) * hd}"
            )
        q, k, v = wqkv.split([nh * hd, ng * hd, ng * hd], dim=0)
        sd[p + "self_attention.linear_qkv.weight"] = torch.cat(
            [q.reshape(ng, q_rows, hidden), k.reshape(ng, hd, hidden), v.reshape(ng, hd, hidden)], dim=1
        ).reshape(-1, hidden)
        sd[p + "self_attention.linear_proj.weight"] = get(h + "attention.wo.weight")
        sd[p + "self_attention.q_layernorm.weight"] = get(h + "attention.q_norm.weight")
        sd[p + "self_attention.k_layernorm.weight"] = get(h + "attention.k_norm.weight")
        sd[p + "input_layernorm.weight"] = get(h + "attention_norm.weight")
        sd[p + "self_attn_bda.post_norm.weight"] = get(h + "post_attention_norm.weight")
        sd[p + "self_attn_bda.weight"] = get(h + "post_attention_residual.scale")
        sd[p + "pre_mlp_layernorm.weight"] = get(h + "ffn_norm.weight")
        sd[p + "mlp_bda.post_norm.weight"] = get(h + "post_ffn_norm.weight")
        sd[p + "mlp_bda.weight"] = get(h + "post_ffn_residual.scale")
        f = h + "feed_forward."
        if L < first_dense:
            sd[p + "mlp.linear_fc1.weight"] = get(f + "up.weight")
            sd[p + "mlp.linear_fc2.weight"] = get(f + "down.weight")
            yield sd, consumed
            log(f"layer {L} mapped (dense) in {time.monotonic() - t0:.1f} s")
            continue
        sd[p + "mlp.router.weight"] = get(f + "gate_kernel").t()
        sd[p + "mlp.router.expert_bias"] = get(f + "router_bias")
        sd[p + "mlp.experts.post_expert_norm.weight"] = get(f + "expert_output_norm.scale")
        sd[p + "mlp.shared_experts.linear_fc1.weight"] = get(f + "shared_up_proj").t()
        sd[p + "mlp.shared_experts.linear_fc2.weight"] = get(f + "shared_down_proj").t()
        sd[p + "mlp.shared_experts.output_norm.weight"] = get(f + "shared_expert_output_norm.scale")
        up, down = get(f + "up_proj"), get(f + "down_proj")  # [E, H, I], [E, I, H]
        if up.shape[0] != num_experts or down.shape[0] != num_experts:
            raise ValueError(
                f"{f}up_proj / down_proj have {up.shape[0]} / {down.shape[0]} experts, config {num_experts}"
            )
        for e in range(num_experts):
            if style == "grouped":
                k1, k2 = f"{p}mlp.experts.linear_fc1.weight{e}", f"{p}mlp.experts.linear_fc2.weight{e}"
            else:
                k1 = f"{p}mlp.experts.local_experts.{e}.linear_fc1.weight"
                k2 = f"{p}mlp.experts.local_experts.{e}.linear_fc2.weight"
            sd[k1] = up[e].t()  # [I, H]
            sd[k2] = down[e].t()  # [H, I]
        yield sd, consumed
        del up, down
        log(f"layer {L} mapped ({num_experts} {style} experts) in {time.monotonic() - t0:.1f} s")


def stream_into_model(model, store, margs, cfg_fields, log):
    """Copy the mapping into ``model``'s own tensors chunk by chunk and free each chunk.

    Raises on a key the model does not have or a shape that differs. Returns ``(sd, consumed)``:
    ``sd`` maps every assigned key to the model's own tensor (no copy), so
    ``native_convert_common.load_validate_save`` still checks the mapping is exact."""
    own = model.state_dict(keep_vars=True)
    assigned = set()
    with torch.no_grad():
        for chunk, consumed in iter_mcore_state_dict(model, store, margs, cfg_fields, log):
            unexpected = sorted(k for k in chunk if k not in own)
            if unexpected:
                raise RuntimeError(
                    f"Ergo mapping: {len(unexpected)} keys the model does not have: {unexpected[:8]}"
                )
            for k, v in chunk.items():
                dst = own[k]
                if tuple(dst.shape) != tuple(v.shape):
                    raise RuntimeError(f"{k}: checkpoint shape {tuple(v.shape)} != model {tuple(dst.shape)}")
                if k in assigned:
                    raise RuntimeError(f"Ergo mapping: {k} assigned twice")
                dst.copy_(v)  # casts into the model's dtype (the fp32 parameters stay fp32)
                assigned.add(k)
            del chunk
    return {k: own[k].detach() for k in assigned}, consumed


def build_mcore_state_dict(model, store, margs, cfg_fields, log):
    """The whole mapping (the logprob-parity harness): streamed into ``model``; returns
    ``(sd, consumed)`` with ``sd`` the model's own tensors."""
    return stream_into_model(model, store, margs, cfg_fields, log)


# ---------------------------------------------------------------------------
# In-process entrypoint (the posttrain hook)
# ---------------------------------------------------------------------------
def convert(
    hf_dir,
    save_dir,
    *,
    dtype="bf16",
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    expert_parallel_size=1,
    ckpt_format=common.DEFAULT_CKPT_FORMAT,
    seq_length=4096,
    make_vocab_size_divisible_by=128,
    moe_grouped_gemm=True,
    master_port=29563,
    log=None,
):
    """Convert an Ergo checkpoint to a Megatron ``torch_dist`` (or legacy ``torch``) checkpoint.

    The model is built on one rank at TP = PP = EP = 1 (``torch_dist`` reshards on load to the
    fine-tune's layout); the requested parallel sizes only need to be valid for it later.
    Host RAM: the whole model in ``dtype`` plus one layer of the checkpoint."""
    if log is None:

        def log(*a):
            print("[ergo-convert]", *a, flush=True)

    common.ensure_megatron_on_path()
    common.assert_bridge_free("entry")
    ckpt_format = common.check_ckpt_format(ckpt_format)
    if ckpt_format == "torch" and max(tensor_parallel_size, pipeline_parallel_size, expert_parallel_size) > 1:
        raise ValueError("Ergo: the legacy 'torch' format loads only at TP = PP = EP = 1; use torch_dist")
    args = SimpleNamespace(
        hf_dir=hf_dir,
        save_dir=save_dir,
        dtype=dtype,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        ckpt_format=ckpt_format,
        seq_length=seq_length,
        make_vocab_size_divisible_by=make_vocab_size_divisible_by,
        moe_grouped_gemm=moe_grouped_gemm,
    )
    cfg = common.read_hf_config(hf_dir)
    fields = derive_megatron_fields(cfg)
    log(
        f"arch: L={fields['num_layers']} h={fields['hidden_size']} heads={fields['num_attention_heads']} "
        f"kv={fields['num_query_groups']} experts={fields['num_experts']} top{fields['moe_router_topk']}"
    )
    margs = build_margs(fields, args)
    margs = common.init_megatron_single_process(margs, master_port, log=log)
    common.assert_bridge_free("post-init")
    model = build_model(margs)
    store = common.SafetensorsStore(hf_dir)
    sd, consumed = stream_into_model(model, store, margs, fields, log)
    common.load_validate_save(model, sd, consumed, store, margs, save_dir, log)
    common.assert_bridge_free("post-save")
    return save_dir
