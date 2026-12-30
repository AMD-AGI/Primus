###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``mistral_large4_text``): numerical tests of the port.

The helper tests (YaRN frequencies, config helpers), the KV-projection backward test and the
converted-checkpoint load test (allgather dispatcher) run on CPU; the model tests marked
``requires_gpu`` use the alltoall dispatcher and skip without a GPU (they run in the port's GPU
checks).

* the YaRN + LeRoPE inverse frequencies against the transformers formula;
* a tiny model (every per-layer kind: dense layer 0, MoE, NoPE layer, KV-sharing consumer,
  shared-indexer layers) built with the port's layer specs (local backend), loaded through the
  converter's mapping from a synthetic consolidated checkpoint, against an eager fp32
  re-implementation of the transformers reference forward (``modeling_mistral_large4.py``),
  for a short sequence (dense causal) and one past ``index_topk`` (sparse DSA path);
(Block-FP8 dequantisation and the converter's other CPU checks are in
``test_mistral_large4_patches.py``.)

* the gradient reaching the KV-source layer includes its consumer's share: compared with a run
  where only the latent the consumer receives is detached (same loss), eager and under full
  recompute. The PP crossing of the latent is tested on CPU in ``test_mistral_large4_patches.py``
  (carrier split / join, empty stage).
"""

import math
from types import SimpleNamespace

import pytest
import torch

# isort: split
# the modules under test import Megatron-LM: skip (not error) where it is not installed
pytest.importorskip("megatron.core")
# isort: split
import torch.nn.functional as F

from primus.backends.megatron.checkpoint import (
    native_loader_mistral_large4_text as conv,
)
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_transformer_config import (
    MistralLarge4TransformerConfig,
)
from primus.backends.megatron.core.transformer.mistral_large4.rotary import (
    yarn_inv_freq,
)

H, NH, NOPE, ROPE, V, LAT, NL = 64, 4, 8, 8, 16, 16, 6
IH, ID, TOPK, E, TOP, FF, MFF, VOCAB = 2, 16, 8, 4, 2, 48, 24, 96
NO_ROPE = [1, 1, 1, 0, 1, 1]
IDX = ["full", "full", "shared", "full", "full", "shared"]
KVSRC = [0, 1, 2, 3, 4, 3]
NO_ROPE[5] = 0  # consumer of layer 3 (NoPE) must be NoPE too


# ---------------------------------------------------------------------------------------------
# eager reference (transformers math, fp32)
# ---------------------------------------------------------------------------------------------
def hf_yarn_inv_freq(dim, base, factor, orig, bf, bs):
    pos = base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
    extra, inter = 1.0 / pos, 1.0 / (factor * pos)

    def corr(n):
        return (dim * math.log(orig / (n * 2 * math.pi))) / (2 * math.log(base))

    low, high = max(math.floor(corr(bf)), 0), min(math.ceil(corr(bs)), dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    f = 1 - ramp
    return inter * (1 - f) + extra * f


def rms(x, w, eps=1e-5):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def rope_il(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def ssmax(q, pos, s, b):  # q [T, heads, d]
    lp = (pos + 1).float().log()
    return q * (s[None, :] * lp[:, None] + b[None, :])[..., None]


def reference_forward(W, ids, topk=TOPK):
    T = ids.numel()
    pos = torch.arange(T)
    inv = hf_yarn_inv_freq(ROPE, 10000.0, 2048.0, 512, 32.0, 1.0) * W["lerope.alpha"].exp()
    ang = pos[:, None].float() * inv[None]
    cos, sin = ang.cos(), ang.sin()
    x = W["tok_embeddings.weight"][ids]
    mask = torch.full((T, T), float("-inf")).triu(1)
    shared, prev_topk = {}, None
    for L in range(NL):
        p = f"layers.{L}."
        a = p + "attention."
        use_rope = NO_ROPE[L]
        r = ROPE if use_rope else 0
        nope = NOPE + (0 if use_rope else ROPE)
        hn = rms(x, W[p + "attention_norm.weight"])
        q = (hn @ W[a + "wq.weight"].T).view(T, NH, NOPE + ROPE)
        q_pass, q_rot = q[..., :nope], q[..., nope:]
        if KVSRC[L] != L:
            kv_c, k_rot = shared["kv"]
        else:
            ckv = hn @ W[a + "wkv_a_with_mqa.weight"].T
            kv_c, k_rot = ckv[:, :LAT], ckv[:, LAT:]
            kv_c = rms(kv_c, W[a + "kv_a_norm.weight"])
            if r:
                k_rot = rope_il(k_rot, cos, sin)
            if L in KVSRC[L + 1 :]:
                shared["kv"] = (kv_c, k_rot)
        if r:
            q_rot = rope_il(q_rot, cos[:, None], sin[:, None])
        qs = ssmax(torch.cat([q_pass, q_rot], -1), pos, W[a + "ssmax_scaling.s"], W[a + "ssmax_scaling.b"])
        kv = (kv_c @ W[a + "wkv_b.weight"].T).view(T, NH, nope + V)
        k_nope, v = kv[..., :nope], kv[..., nope:]
        k = torch.cat([k_nope, k_rot[:, None].expand(-1, NH, -1)], -1) if r else k_nope
        if IDX[L] == "full":
            i = a + "indexer."
            qi = F.layer_norm(hn, (H,), W[i + "q_input_norm.weight"], W[i + "q_input_norm.bias"], 1e-6)
            qi = (qi @ W[i + "wq_b.weight"].T).view(T, IH, ID)
            qi = ssmax(qi, pos, W[i + "ssmax_scaling.s"], W[i + "ssmax_scaling.b"])
            ki = F.layer_norm(
                hn @ W[i + "wk.weight"].T, (ID,), W[i + "k_norm.weight"], W[i + "k_norm.bias"], 1e-6
            )
            if use_rope:
                qi = torch.cat([rope_il(qi[..., :ROPE], cos[:, None], sin[:, None]), qi[..., ROPE:]], -1)
                ki = torch.cat([rope_il(ki[..., :ROPE], cos, sin), ki[..., ROPE:]], -1)
            sc = F.relu(torch.einsum("thd,sd->ths", qi, ki) * ID**-0.5)
            wts = (hn @ W[i + "weights_proj.weight"].T) * IH**-0.5
            score = (wts[..., None] * sc).sum(1) + mask
            prev_topk = score.topk(min(topk, T), dim=-1).indices
        keep = torch.zeros(T, T, dtype=torch.bool).scatter(-1, prev_topk, True)
        m = mask.masked_fill(~keep, float("-inf"))
        att = torch.einsum("thd,shd->hts", qs, k) * (NOPE + ROPE) ** -0.5 + m
        o = torch.einsum("hts,shd->thd", att.softmax(-1), v).reshape(T, NH * V)
        x = x + o @ W[a + "wo.weight"].T
        hn = rms(x, W[p + "ffn_norm.weight"])

        def mlp(z, pre):
            return (F.silu(z @ W[pre + "w1.weight"].T) * (z @ W[pre + "w3.weight"].T)) @ W[
                pre + "w2.weight"
            ].T

        if L == 0:
            x = x + mlp(hn, p + "feed_forward.")
        else:
            probs = (hn @ W[p + "gate.weight"].T).softmax(-1)
            tw, ti = probs.topk(TOP, -1)
            tw = tw / tw.sum(-1, keepdim=True)
            out = torch.zeros_like(hn)
            for e in range(E):
                sel = ti == e
                wgt = (tw * sel).sum(-1, keepdim=True)
                out = out + wgt * mlp(hn, p + f"experts.{e}.")
            x = x + out + mlp(hn, p + "shared_experts.")
    x = rms(x, W["norm.weight"])
    logits = x @ W["output.weight"].T
    return 30.0 * torch.tanh(logits / 30.0)


def make_weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*s, scale=0.08):
        return torch.randn(*s, generator=g) * scale

    W = {
        "tok_embeddings.weight": r(VOCAB, H, scale=1.0),
        "norm.weight": 1 + r(H),
        "output.weight": r(VOCAB, H),
        "lerope.alpha": r(ROPE // 2, scale=0.3),
    }
    for L in range(NL):
        p, a = f"layers.{L}.", f"layers.{L}.attention."
        rr = ROPE if NO_ROPE[L] else 0
        nope = NOPE + ROPE - rr
        W[p + "attention_norm.weight"] = 1 + r(H)
        W[p + "ffn_norm.weight"] = 1 + r(H)
        W[a + "wq.weight"] = r(NH * (NOPE + ROPE), H)
        if KVSRC[L] == L:
            W[a + "wkv_a_with_mqa.weight"] = r(LAT + rr, H)
            W[a + "kv_a_norm.weight"] = 1 + r(LAT)
        W[a + "wkv_b.weight"] = r(NH * (nope + V), LAT)
        W[a + "wo.weight"] = r(H, NH * V)
        W[a + "ssmax_scaling.s"] = r(NH, scale=0.3)
        W[a + "ssmax_scaling.b"] = 1 + r(NH)
        if IDX[L] == "full":
            i = a + "indexer."
            W[i + "q_input_norm.weight"] = 1 + r(H)
            # positive indexer q and k (q.k > 0): no relu-zero ties in the top-k, so the selected key
            # set is unique and the port's and the reference's top-k agree exactly
            W[i + "q_input_norm.bias"] = 2.0 + r(H)
            W[i + "wq_b.weight"] = 0.3 + r(IH * ID, H, scale=0.1)
            W[i + "wk.weight"] = r(ID, H, scale=0.5)
            W[i + "k_norm.weight"] = 1 + r(ID)
            W[i + "k_norm.bias"] = 3.0 + r(ID)
            W[i + "weights_proj.weight"] = r(IH, H, scale=0.5).abs()
            W[i + "ssmax_scaling.s"] = r(IH, scale=0.3)
            W[i + "ssmax_scaling.b"] = 1 + r(IH)
        if L == 0:
            for w, shape in (("w1", (FF, H)), ("w3", (FF, H)), ("w2", (H, FF))):
                W[p + f"feed_forward.{w}.weight"] = r(*shape)
        else:
            W[p + "gate.weight"] = r(E, H, scale=0.5)
            for e in range(E):
                for w, shape in (("w1", (MFF, H)), ("w3", (MFF, H)), ("w2", (H, MFF))):
                    W[p + f"experts.{e}.{w}.weight"] = r(*shape)
            for w, shape in (("w1", (MFF, H)), ("w3", (MFF, H)), ("w2", (H, MFF))):
                W[p + f"shared_experts.{w}.weight"] = r(*shape)
    return W


class DictStore:
    """A ``SafetensorsStore`` stand-in over a dict (the converter's ``store.get`` / ``all_keys``)."""

    def __init__(self, d):
        self.d = d

    def get(self, name, dtype):
        return self.d[name].to(dtype)

    def has(self, name):
        return name in self.d

    def all_keys(self):
        return set(self.d)


def build_config(**overrides):
    kwargs = dict(
        num_layers=NL,
        hidden_size=H,
        ffn_hidden_size=FF,
        num_attention_heads=NH,
        kv_channels=V,
        q_lora_rank=None,
        kv_lora_rank=LAT,
        qk_head_dim=NOPE,
        qk_pos_emb_head_dim=ROPE,
        v_head_dim=V,
        rope_type="yarn",
        rotary_base=10000.0,
        rotary_scaling_factor=2048.0,
        original_max_position_embeddings=512,
        beta_fast=32.0,
        beta_slow=1.0,
        mscale=0.0,
        mscale_all_dim=0.0,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        gated_linear_unit=True,
        activation_func=F.silu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        num_moe_experts=E,
        moe_router_topk=TOP,
        moe_ffn_hidden_size=MFF,
        moe_shared_expert_intermediate_size=MFF,
        moe_router_score_function="softmax",
        moe_router_pre_softmax=False,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=False,
        first_k_dense_replace=1,
        no_rope_layers=NO_ROPE,
        indexer_types=IDX,
        kv_source_layers=KVSRC,
        index_n_heads=IH,
        index_head_dim=ID,
        index_topk=TOPK,
        final_logit_softcapping=30.0,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        transformer_impl="local",
        bias_dropout_fusion=False,
        masked_softmax_fusion=False,
        attention_softmax_in_fp32=True,
        apply_rope_fusion=False,
        persist_layer_norm=False,
    )
    kwargs.update(overrides)
    return MistralLarge4TransformerConfig(**kwargs)


requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Megatron's MoE dispatcher needs a GPU"
)


def _te_test_env():
    """A MonkeyPatch with TE's CPU-offload context off and the image's NVTE_* attention
    selections removed (the image bakes NVTE_FLASH_ATTN=0); call ``.undo()`` after."""
    import megatron.core.transformer.transformer_block as tb

    mp = pytest.MonkeyPatch()
    mp.setattr(tb, "get_cpu_offload_context", None)  # TE's offload context is not needed here
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        mp.delenv(name, raising=False)
    return mp


@pytest.fixture(scope="module")
def model_and_weights():

    mp = _te_test_env()
    cleanup = None
    try:
        cleanup = _parallel_state_for_cpu()
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        model_parallel_cuda_manual_seed(1234)
        from primus.backends.megatron.core.models.mistral_large4.mistral_large4_builders import (
            build_mistral_large4_model,
        )

        torch.manual_seed(0)
        cfg = build_config()
        cfg.use_cpu_initialization = False
        model = build_mistral_large4_model(cfg, vocab_size=VOCAB, max_sequence_length=4096).cuda().eval()
        W = make_weights()
        # release tensors outside the text decoder, and a layer past num_layers (a depth-reduced cut):
        # recognised and consumed, never mapped into the model
        extra = {
            "vision_encoder.transformer.layers.0.attention.wq.weight": torch.zeros(2, 2),
            "mtp_dspark.output.weight": torch.zeros(2, 2),
            f"layers.{NL}.attention.wq.weight": torch.zeros(2, 2),
        }
        margs = SimpleNamespace(
            params_dtype=torch.float32, num_layers=NL, num_experts=E, moe_layer_freq=[0] + [1] * (NL - 1)
        )
        logged = []
        sd, consumed = conv.build_mcore_state_dict(
            model, DictStore({**W, **extra}), margs, {"_num_shared_experts": 1}, logged.append
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not [k for k in missing if "_extra_state" not in k], missing
        assert not unexpected, unexpected
        assert consumed == set(W) | set(extra), sorted(set(W) - consumed)
        assert not set(extra) & set(sd)
        assert any("not part of this text model" in str(x) and "3 tensors" in str(x) for x in logged), logged
        yield model, W
    finally:
        mp.undo()
        if cleanup is not None:
            cleanup()


def run_port(model, ids):
    ids = ids.cuda()
    pos = torch.arange(ids.numel(), device="cuda")[None]
    with torch.no_grad():
        out = model(ids[None], pos, attention_mask=None)
    return out[0].float().cpu()


def test_yarn_inv_freq_matches_transformers():
    a = yarn_inv_freq(64, 10000.0, 2048.0, 512, 32.0, 1.0)
    b = hf_yarn_inv_freq(64, 10000.0, 2048.0, 512, 32.0, 1.0)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_config_per_layer_helpers():
    cfg = build_config()
    assert [cfg.index_source_layer(i) for i in range(NL)] == [0, 1, 1, 3, 4, 4]
    assert cfg.stores_kv(3) and not cfg.stores_kv(4) and cfg.kv_source_layer(5) == 3
    nope = cfg.layer_config(3)
    assert nope.qk_pos_emb_head_dim == 0 and nope.qk_head_dim == NOPE + ROPE
    assert cfg.layer_config(0) is cfg
    # asked on the NoPE copy, a rope layer gets the model config (not the copy's 0 rope dims)
    assert nope.layer_config(0) is cfg and nope.layer_config(5) is nope
    # every NoPE layer gets the same NoPE config object, re-synced with the model config: an
    # attribute set later on the model config reaches it; the model config keeps its own split
    assert cfg.layer_config(5) is nope  # layer 5 is NoPE too
    cfg.some_late_setting = 7
    assert cfg.layer_config(3).some_late_setting == 7
    # a copy builds its own NoPE config: the original's is not re-synced from the copy
    import copy as _copy

    twin = _copy.copy(cfg)
    twin.some_late_setting = 8
    assert twin.layer_config(3) is not nope and twin.layer_config(3).some_late_setting == 8
    assert cfg.layer_config(3) is nope and nope.some_late_setting == 7
    assert cfg.qk_pos_emb_head_dim == ROPE and cfg.qk_head_dim == NOPE
    # the NoPE cache is no dataclass field: asdict / astuple (Megatron calls asdict on configs)
    # work after layer_config, on the model config and on its NoPE copy
    import dataclasses

    for c in (cfg, nope, twin):
        d = dataclasses.asdict(c)
        assert "_nope_config" not in d and "_nope_owner" not in d
        dataclasses.astuple(c)
    # asdict round-trips (the derived shared-KV layer is no init=False field)
    assert type(cfg)(**dataclasses.asdict(cfg)).kv_source_layer(5) == 3
    # 0-based indices only: a negative index (an off-by-one from 1-based layer_number) is refused
    for bad in (-1, NL):
        with pytest.raises(IndexError, match="outside"):
            cfg.index_source_layer(bad)
        with pytest.raises(IndexError, match="outside"):
            cfg.kv_source_layer(bad)


def test_config_mscale_all_dim_parsed():
    for zero in ("0", "0.0", 0, None, "  "):
        assert build_config(mscale_all_dim=zero).mscale_all_dim == 0.0
    with pytest.raises(ValueError, match="must be 0"):
        build_config(mscale_all_dim="1.0")
    with pytest.raises(ValueError, match="not a number"):
        build_config(mscale_all_dim=False)


def test_config_refuses_apply_rope_fusion():
    """apply_rope_fusion is refused with this model's reason (not Megatron's 'only works with YARN')."""
    with pytest.raises(ValueError, match="applies its own YaRN"):
        build_config(apply_rope_fusion=True)
    with pytest.raises(ValueError, match="applies its own YaRN"):
        build_config(apply_rope_fusion="yes")
    # an env-substituted off value is stored as False (Megatron's MLA reads it by truthiness)
    for off in ("no", "false", "0", None):
        assert build_config(apply_rope_fusion=off).apply_rope_fusion is False


def test_config_final_logit_softcapping_checked():
    import dataclasses

    base = build_config()
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    cfg = type(base)(**{**fields, "final_logit_softcapping": "30.0"})
    assert cfg.final_logit_softcapping == 30.0 and isinstance(cfg.final_logit_softcapping, float)
    for bad in (True, "inf", float("inf"), float("nan"), 0, -1.0, "x"):
        with pytest.raises(ValueError, match="final_logit_softcapping"):
            type(base)(**{**fields, "final_logit_softcapping": bad})
    with pytest.warns(UserWarning, match="unset"):
        assert type(base)(**{**fields, "final_logit_softcapping": " "}).final_logit_softcapping is None


@pytest.mark.parametrize(
    "k, err",
    [
        (-1, "must be >= 0"),
        (NL + 1, "must be in"),
        ("x", "not a whole number"),
        (True, "not a whole number"),
        (2.7, "not a whole number"),
    ],
)
def test_config_first_k_dense_replace_checked(k, err):
    import dataclasses

    base = build_config()
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    with pytest.raises(ValueError, match=err):
        type(base)(**{**fields, "first_k_dense_replace": k})
    cfg = type(base)(**{**fields, "first_k_dense_replace": "2"})
    assert cfg.first_k_dense_replace == 2


@requires_gpu
@pytest.mark.parametrize("T", [6, 13])  # 13 > index_topk = 8: the sparse DSA path
def test_logits_match_reference(model_and_weights, T):
    model, W = model_and_weights
    ids = torch.randint(0, VOCAB, (T,), generator=torch.Generator().manual_seed(T))
    ref = reference_forward(W, ids)
    out = run_port(model, ids)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def _source_grad(model, ids, detach_latent=False, recompute=False):
    """Gradient of layer 3's (the KV source's) kv_a weight. With ``detach_latent`` the latent the
    consumer layer 5 receives is detached (everything else, its output and the loss included, is
    unchanged), so the difference of the two gradients is exactly the share that flows back through
    the shared latent."""
    pos = torch.arange(ids.numel(), device="cuda")[None]
    consumer = model.decoder.layers[5].self_attention
    cfg = model.config
    old = (cfg.recompute_granularity, cfg.recompute_method, cfg.recompute_num_layers)
    if recompute:
        cfg.recompute_granularity, cfg.recompute_method, cfg.recompute_num_layers = "full", "uniform", 2
    orig_set = consumer.set_forward_context
    if detach_latent:

        def set_detached(ctx, latent=None):
            orig_set(ctx, None if latent is None else latent.detach())

        consumer.set_forward_context = set_detached
    # the block caches its chunk plan per mode (build-time settings): drop it so the recompute
    # settings set here are read, and again afterwards so later runs see the restored ones
    model.decoder.__dict__.pop("_plan_cache", None)
    from megatron.core import tensor_parallel

    real_checkpoint, checkpointed = tensor_parallel.checkpoint, []

    def counting_checkpoint(*a, **k):
        checkpointed.append(1)
        return real_checkpoint(*a, **k)

    tensor_parallel.checkpoint = counting_checkpoint
    model.zero_grad(set_to_none=True)
    model.train()
    try:
        loss = model(ids[None], pos, attention_mask=None).float().pow(2).mean()
        loss.backward()
        # full recompute really ran through checkpoint (and the plain run did not)
        assert bool(checkpointed) is recompute, (recompute, len(checkpointed))
        return loss.detach(), model.decoder.layers[3].self_attention.linear_kv_down_proj.weight.grad.clone()
    finally:
        tensor_parallel.checkpoint = real_checkpoint
        consumer.set_forward_context = orig_set
        cfg.recompute_granularity, cfg.recompute_method, cfg.recompute_num_layers = old
        model.decoder.__dict__.pop("_plan_cache", None)
        model.eval()


@requires_gpu
def test_kv_source_gets_consumer_gradient(model_and_weights):
    model, _ = model_and_weights
    ids = torch.randint(0, VOCAB, (6,), generator=torch.Generator().manual_seed(1)).cuda()
    loss, with_consumer = _source_grad(model, ids)
    loss_d, detached = _source_grad(model, ids, detach_latent=True)
    # same forward: detaching changes nothing but the gradient path through the shared latent
    torch.testing.assert_close(loss_d, loss, rtol=0, atol=0)
    # the consumer's share reaches the source's kv_a projection through the latent it reads
    share = (with_consumer - detached).abs().max()
    assert share > 1e-6 * with_consumer.abs().max(), "no gradient through the shared latent"
    assert not hasattr(model.decoder.layers[5].self_attention, "linear_kv_down_proj")
    # full recompute (chunks of 2 layers: 3 and 5 sit in different chunks, so the latent crosses a
    # checkpoint boundary) gives the same gradient, consumer share included
    _, recomputed = _source_grad(model, ids, recompute=True)
    torch.testing.assert_close(recomputed, with_consumer, rtol=1e-5, atol=1e-6)
    _, recomputed_detached = _source_grad(model, ids, detach_latent=True, recompute=True)
    torch.testing.assert_close(recomputed_detached, detached, rtol=1e-5, atol=1e-6)


def test_backward_kv_proj_on_consumer_layer():
    """Delayed weight-gradient (backward_dw): a KV-consumer layer has no linear_kv_down_proj; the
    override runs only the projections the layer owns (attention.py ``_backward_kv_proj``)."""
    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        MistralLarge4Attention,
    )

    calls = []
    up = SimpleNamespace(backward_dw=lambda: calls.append("up"))
    down = SimpleNamespace(backward_dw=lambda: calls.append("down"))
    consumer = SimpleNamespace(consumes_kv=True, linear_kv_up_proj=up)
    MistralLarge4Attention._backward_kv_proj(consumer)
    assert calls == ["up"]
    calls.clear()
    owner = SimpleNamespace(consumes_kv=False, linear_kv_up_proj=up, linear_kv_down_proj=down)
    MistralLarge4Attention._backward_kv_proj(owner)
    assert calls == ["up", "down"]


def test_set_for_recompute_input_layernorm_on_consumer_and_owner(monkeypatch):
    """FP8 / FP4 input-layernorm recompute marking: a KV-consumer layer (no linear_kv_down_proj)
    marks nothing; an owner layer calls Megatron's MLA version."""
    from megatron.core.transformer.multi_latent_attention import MLASelfAttention

    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        MistralLarge4Attention,
    )

    called = []
    monkeypatch.setattr(
        MLASelfAttention, "set_for_recompute_input_layernorm", lambda self: called.append(self)
    )
    consumer = MistralLarge4Attention.__new__(MistralLarge4Attention)
    consumer.__dict__["consumes_kv"] = True
    consumer.set_for_recompute_input_layernorm()
    assert called == []
    owner = MistralLarge4Attention.__new__(MistralLarge4Attention)
    owner.__dict__["consumes_kv"] = False
    owner.set_for_recompute_input_layernorm()
    assert called == [owner]


@requires_gpu
def test_mla_up_proj_recompute_matches(model_and_weights):
    """Selective recompute of the MLA up-projections (recompute_modules: mla_up_proj) runs through
    CheckpointWithoutOutput in ``_qkv`` and gives the gradients of the plain run, also on the
    sparse path (T > index_topk) and on the KV-consumer layer."""
    model, _ = model_and_weights
    ids = torch.randint(0, VOCAB, (13,), generator=torch.Generator().manual_seed(2)).cuda()
    pos = torch.arange(ids.numel(), device="cuda")[None]
    attns = [layer.self_attention for layer in model.decoder.layers]

    from megatron.core import tensor_parallel

    real = tensor_parallel.CheckpointWithoutOutput
    events = []  # (kind, checkpoint id): created / checkpointed / discarded / recomputed

    class Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            events.append(("created", id(self)))

        def checkpoint(self, *a, **k):
            events.append(("checkpoint", id(self)))
            return super().checkpoint(*a, **k)

        def discard_output_and_register_recompute(self, *a, **k):
            events.append(("discard", id(self)))
            return super().discard_output_and_register_recompute(*a, **k)

        def _recompute(self, *a, **k):
            events.append(("recompute", id(self)))
            return super()._recompute(*a, **k)

    def grads(recompute, monkeypatch_ctx):
        saved = [a.recompute_up_proj for a in attns]
        for a in attns:
            a.recompute_up_proj = recompute
        model.zero_grad(set_to_none=True)
        model.train()
        events.clear()
        try:
            with monkeypatch_ctx() as mp:
                mp.setattr(tensor_parallel, "CheckpointWithoutOutput", Spy)
                model(ids[None], pos, attention_mask=None).float().pow(2).mean().backward()
            return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, list(
                events
            )
        finally:
            for a, v in zip(attns, saved):
                a.recompute_up_proj = v
            model.eval()

    (plain, plain_events), (rec, rec_events) = grads(False, pytest.MonkeyPatch.context), grads(
        True, pytest.MonkeyPatch.context
    )
    # the plain run never checkpoints; the recompute run checkpoints the up-projection of every
    # layer once, discards its output after the core attention and recomputes it in backward
    assert plain_events == []
    kinds = [k for k, _ in rec_events]
    n = len(attns)
    assert kinds.count("created") == n and kinds.count("checkpoint") == n, kinds
    assert kinds.count("discard") == n, kinds
    # the Spy records "recompute" through Megatron's CheckpointWithoutOutput._recompute: an API change
    # that removes it must show here, not skip the check
    assert hasattr(real, "_recompute"), "CheckpointWithoutOutput has no _recompute: update this test"
    assert kinds.count("recompute") == n, kinds
    assert plain.keys() == rec.keys() and any("layers.5.self_attention.linear_kv_up_proj" in k for k in rec)
    for k in plain:
        torch.testing.assert_close(rec[k], plain[k], rtol=1e-5, atol=1e-6)


@requires_gpu
def test_mla_up_proj_recompute_is_wired_from_the_config(model_and_weights):
    """recompute_granularity selective with recompute_modules [mla_up_proj] in the config turns on
    recompute_up_proj on every layer's attention (Megatron's MLA reads the config); the default
    config leaves it off. The test above then sets the flag directly."""
    import dataclasses

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_builders import (
        build_mistral_large4_model,
    )

    model, _ = model_and_weights
    assert not any(layer.self_attention.recompute_up_proj for layer in model.decoder.layers)
    base = build_config()
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    cfg = type(base)(**{**fields, "recompute_granularity": "selective", "recompute_modules": ["mla_up_proj"]})
    cfg.use_cpu_initialization = False
    selective = build_mistral_large4_model(cfg, vocab_size=VOCAB, max_sequence_length=4096)
    assert all(layer.self_attention.recompute_up_proj for layer in selective.decoder.layers)


def _parallel_state_for_cpu():
    """A one-rank gloo world and Megatron's parallel state (kept when a fixture already made them);
    returns a cleanup callable."""
    from megatron.core import parallel_state as ps

    created_pg = not torch.distributed.is_initialized()
    if created_pg:
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        torch.distributed.init_process_group(
            "gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0
        )
    created_ps = not ps.model_parallel_is_initialized()
    if created_ps:
        ps.initialize_model_parallel(1, 1)

    def cleanup():
        if created_ps:
            ps.destroy_model_parallel()
        if created_pg:
            torch.distributed.destroy_process_group()

    return cleanup


def test_converted_checkpoint_loads_strictly(tmp_path):
    """The converter's mapping, saved as torch_dist and loaded into a fresh model with Megatron's
    strictest check (StrictHandling.RAISE_ALL: no model tensor missing from the checkpoint, no
    checkpoint tensor left unread) and ``load_state_dict(strict=True)``, gives back every weight
    exactly: dense layer 0, MoE experts, shared expert, router, NoPE layer, KV-sharing consumer
    (no kv_a), shared-indexer layers (no indexer), LeRoPE alpha, embedding and head. CPU only."""
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.validation import StrictHandling

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_builders import (
        build_mistral_large4_model,
    )

    mp = _te_test_env()
    cleanup = None
    try:
        if not torch.cuda.is_available():  # Megatron's YarnRotaryEmbedding asks for the current CUDA device
            mp.setattr(torch.cuda, "current_device", lambda: "cpu")
            mp.setattr(torch.cuda, "synchronize", lambda *a, **k: None)  # the torch_dist writer's D2H sync
        # inside the try: a failing setup still undoes the patches above
        cleanup = _parallel_state_for_cpu()
        cfg = build_config()
        # allgather dispatcher: the alltoall one makes a CUDA stream when it is built; the weights and
        # their checkpoint keys do not depend on the dispatcher
        cfg.moe_token_dispatcher_type = "allgather"
        torch.manual_seed(0)
        model = build_mistral_large4_model(cfg, vocab_size=VOCAB, max_sequence_length=4096)
        W = make_weights()
        margs = SimpleNamespace(
            params_dtype=torch.float32, num_layers=NL, num_experts=E, moe_layer_freq=[0] + [1] * (NL - 1)
        )
        sd, consumed = conv.build_mcore_state_dict(
            model, DictStore(W), margs, {"_num_shared_experts": 1}, lambda *a: None
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not [k for k in missing if "_extra_state" not in k] and not unexpected
        assert consumed == set(W)
        want = {k: v.clone() for k, v in model.state_dict().items() if torch.is_tensor(v)}

        ckpt = tmp_path / "torch_dist"
        ckpt.mkdir()
        # the conversion's save: SwiGLU halves written from the model's own memory (no clone)
        with conv.save_without_copies(model):
            sharded = model.sharded_state_dict()
            _assert_fc1_halves_alias_model(model, sharded)
            dist_checkpointing.save(sharded, str(ckpt))
        # outside the block the model's own sharded_state_dict is back (not the aliasing wrapper)
        assert "sharded_state_dict" not in vars(model)

        # Megatron's load_tensors_metadata passes every TensorProperties field to torch.empty; a
        # torch whose TensorProperties has ``strides`` then fails in the strict (RAISE_ALL) check,
        # in Megatron, before any of the port's code runs. Drop that one key for meta tensors here.
        _empty = torch.empty

        def _empty_without_strides(*a, strides=None, **kw):
            return _empty(*a, **kw)

        mp.setattr(torch, "empty", _empty_without_strides)
        torch.manual_seed(1)  # a different random init: every value must come from the checkpoint
        fresh = build_mistral_large4_model(cfg, vocab_size=VOCAB, max_sequence_length=4096)
        before = {k: v.clone() for k, v in fresh.state_dict().items() if torch.is_tensor(v)}
        loaded = dist_checkpointing.load(
            fresh.sharded_state_dict(), str(ckpt), strict=StrictHandling.RAISE_ALL
        )
        fresh.load_state_dict(loaded, strict=True)
        got = {k: v for k, v in fresh.state_dict().items() if torch.is_tensor(v)}
        assert got.keys() == want.keys()
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol=0, atol=0, msg=k)
        # the weights did change from the fresh init (a no-op load would also compare equal to itself)
        changed = [k for k in want if not torch.equal(before[k], got[k])]
        assert any("local_experts" in k for k in changed) and "output_layer.weight" in changed
        assert any(".mlp.router.weight" in k for k in changed)
        assert any(".self_attention.indexer." in k for k in changed)

    finally:
        if cleanup is not None:
            cleanup()
        mp.undo()


def _assert_fc1_halves_alias_model(model, sharded):
    """The fused fc1 gate | up halves of the conversion's save point into the model's own fc1
    memory (no copy), with a storage that is exactly their bytes (the writer does not clone)."""
    from megatron.core.dist_checkpointing.dict_utils import nested_values
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    params = {n: p for n, p in model.named_parameters() if n.endswith("linear_fc1.weight")}
    assert params
    seen = 0
    for st in nested_values(sharded):
        if not isinstance(st, ShardedTensor) or "linear_fc1.weight" not in st.key or st.data is None:
            continue
        d = st.data
        if d.device.type == "cpu":  # storage_exact_alias acts on host tensors (the conversion's)
            assert d.untyped_storage().nbytes() == d.numel() * d.element_size(), st.key
        hits = [
            p
            for p in params.values()
            if p.data_ptr() <= d.data_ptr() < p.data_ptr() + p.numel() * p.element_size()
        ]
        assert hits, f"{st.key}: not a view of the model's fc1 memory"
        seen += 1
    assert seen >= 2 * len(params)  # a gate and an up half per fc1


def test_storage_exact_alias_shares_memory():
    """The conversion's torch_dist save hands the writer tensors whose storage is exactly their
    bytes (the writer clones any other CPU view): the gate | up halves of a fused fc1 alias the
    model's memory, same values, no copy; a whole tensor is returned as it is."""
    w = torch.arange(24, dtype=torch.float32).view(6, 4)
    gate, up = torch.chunk(w, 2, dim=0)
    for half in (gate, up):
        a = conv.storage_exact_alias(half)
        assert torch.equal(a, half) and a.shape == half.shape
        assert a.untyped_storage().nbytes() == half.numel() * half.element_size()
        assert a.data_ptr() == half.data_ptr()  # same memory
    w2 = torch.zeros(3)
    assert conv.storage_exact_alias(w2) is w2
    a = conv.storage_exact_alias(up)
    w[3, 0] = -1.0  # a write to the model's tensor shows through the alias
    assert a[0, 0].item() == -1.0


def test_fp32_tensors_stay_fp32_through_a_bf16_cast():
    """Float16Module casts the model to bf16 (``module.bfloat16()``, i.e. ``_apply``): the LeRoPE
    ``alpha`` and the indexer's ``weights_proj`` / SSMax ``s`` / ``b`` keep fp32 and their exact
    values; the indexer's other buffers become bf16."""
    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        MistralLarge4Indexer,
    )
    from primus.backends.megatron.core.transformer.mistral_large4.rotary import (
        MistralLarge4RotaryEmbedding,
    )

    cfg = build_config()
    rotary = MistralLarge4RotaryEmbedding(cfg)
    alpha = torch.randn_like(rotary.alpha) * 1e-3 + 0.1234567  # not representable in bf16
    rotary.alpha.copy_(alpha)
    inv = rotary._inv_freq.clone()
    rotary.bfloat16()
    assert rotary.alpha.dtype == torch.float32 and torch.equal(rotary.alpha, alpha)
    # the YaRN inverse frequencies too (a non-persistent buffer): fp32 and unrounded
    assert rotary._inv_freq.dtype == torch.float32 and torch.equal(rotary._inv_freq, inv)

    indexer = MistralLarge4Indexer(cfg)
    kept = {}
    # the names the reference keeps in fp32, written out: dropping one from the production tuple
    # must fail here, not silently stop checking it
    for name in ("weights_proj", "ssmax_s", "ssmax_b"):
        t = getattr(indexer, name)
        t.copy_(torch.randn_like(t) * 1e-3 + 0.1234567)
        kept[name] = t.clone()
    indexer.to(torch.bfloat16)
    for name, want in kept.items():
        got = getattr(indexer, name)
        assert got.dtype == torch.float32 and torch.equal(got, want), name
    assert indexer.wq_b.dtype == torch.bfloat16  # the other buffers follow the cast


def test_lerope_alpha_is_a_frozen_buffer():
    """The fused LeRoPE kernel (fused_lerope, the default) skips the frequency gradient when the
    frequencies need none: that relies on alpha being a buffer, never a trained parameter. Guard
    it on the CPU: alpha is in the state dict (loaded), not in parameters()."""
    from primus.backends.megatron.core.transformer.mistral_large4.rotary import (
        MistralLarge4RotaryEmbedding,
    )

    rotary = MistralLarge4RotaryEmbedding(build_config())
    assert "alpha" in dict(rotary.named_buffers())
    assert "alpha" in rotary.state_dict()
    assert not list(rotary.parameters())
    assert not rotary.alpha.requires_grad
    assert not rotary.scaled_inv_freq().requires_grad


def test_router_selects_experts_as_the_reference():
    """MistralLarge4TopKRouter's selection (reference_topk) is the reference's: the top-k of the fp32
    softmax over all experts; Megatron's routing then gives the softmax over the selected logits,
    equal to the reference's renormalised probabilities."""
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        _ReferenceSelection,
        reference_topk,
    )

    torch.manual_seed(0)
    logits = torch.randn(64, 128) * 0.05
    # a near-tie: two logits 1e-7 apart
    logits[0, 35] = 0.042927
    logits[0, 78] = 0.0429271
    logits[0, :35] = logits[0, 36:78] = logits[0, 79:] = -1.0
    # the reference (MistralLarge4TextTopkRouter, n_group 1)
    scores = logits.float().softmax(-1)
    ref_idx = torch.topk(scores, k=4, dim=-1, sorted=False)[1]
    ref_w = scores.gather(1, ref_idx)
    ref_w = ref_w / (ref_w.sum(-1, keepdim=True) + 1e-20)

    _, idx = reference_topk(logits, 4)
    assert torch.equal(idx.sort(-1).values, ref_idx.sort(-1).values)

    # a near-tie that decides the 4th expert: three clear winners, then two logits one or a few
    # ulps apart whose fp32 softmax values are equal (or swap). Find one where the reference's
    # selection (top-k of the softmax) differs from the raw-logit top-k, then check that
    # reference_topk follows the softmax, not the raw logits.
    deciding = None
    for ulps in range(1, 64):
        hi = torch.tensor(0.0429271)
        lo = hi.clone()
        for _ in range(ulps):
            lo = torch.nextafter(lo, torch.tensor(-1.0))
        for i_hi, i_lo in ((78, 35), (35, 78)):
            row = torch.full((1, 128), -1.0)
            row[0, :3] = torch.tensor([2.0, 1.9, 1.8])
            row[0, i_hi], row[0, i_lo] = hi, lo
            soft = torch.topk(row.float().softmax(-1), k=4, dim=-1).indices.sort(-1).values
            raw = torch.topk(row, k=4, dim=-1).indices.sort(-1).values
            if not torch.equal(soft, raw):
                deciding = (row, soft)
                break
        if deciding is not None:
            break
    assert deciding is not None, "no fp32 near-tie found where softmax and raw-logit top-k differ"
    row, soft = deciding
    assert torch.equal(reference_topk(row, 4)[1].sort(-1).values, soft)
    probs, routing_map = topk_routing_with_score_function(
        logits,
        4,
        use_pre_softmax=False,
        scaling_factor=1.0,
        score_function="softmax",
        router_replay=_ReferenceSelection(),
    )
    ref_dense = torch.zeros_like(logits).scatter(1, ref_idx, ref_w)
    assert torch.equal(routing_map, ref_dense > 0)
    torch.testing.assert_close(probs, ref_dense, rtol=1e-6, atol=1e-7)


def test_router_one_expert_group_keeps_the_reference_selection():
    """num_groups / group_topk of 1 (the release's n_group) is a no-op: the selection stays the
    reference's, never Megatron's raw-logit top-k."""
    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        _ReferenceSelection,
        reference_topk,
    )

    torch.manual_seed(0)
    scores = torch.randn(8, 16)

    def _not_called(*a, **k):
        raise AssertionError("default_compute_topk must not be called")

    got = _ReferenceSelection().get_replay_topk(
        scores, 2, num_groups=1, group_topk=1, default_compute_topk=_not_called
    )
    want = reference_topk(scores, 2)
    assert torch.equal(got[1], want[1]) and torch.equal(got[0], want[0])


@pytest.mark.parametrize(
    "overrides",
    [
        {"moe_router_num_groups": 2},
        {"moe_router_group_topk": 2},
        {"moe_router_pre_softmax": True},
        {"moe_router_score_function": "sigmoid"},
        {"moe_router_fusion": True},
        {"moe_router_dtype": None},  # bf16 logits: the fp32 selection would not match the reference
        {"moe_router_dtype": "fp64"},
        {"moe_router_enable_expert_bias": True},
        {"moe_router_topk_scaling_factor": 2.5},
        {"moe_router_topk_scaling_factor": 0.0},  # zeroes every weight: not read as 1
        {"moe_router_force_load_balancing": True},
        {"moe_router_force_biased": 0.5},
        {"moe_expert_capacity_factor": 1.0},
        {"moe_pad_expert_input_to_capacity": True},
        {"moe_input_jitter_eps": 0.01},
        {"moe_router_load_balancing_type": "sinkhorn"},
        {"moe_router_load_balancing_type": ["sinkhorn"]},  # Megatron also takes a list
        {"moe_router_load_balancing_type": ["aux_loss", "quantile_balancing"]},
    ],
)
def test_router_refuses_expert_groups_and_other_scoring(monkeypatch, overrides):
    from types import SimpleNamespace

    from primus.backends.megatron.core.transformer.mistral_large4 import router as r

    base_inits = []
    monkeypatch.setattr(r.TopKRouter, "__init__", lambda self, config, *a, **k: base_inits.append(1))
    base = dict(
        moe_router_score_function="softmax",
        moe_router_pre_softmax=False,
        moe_router_num_groups=None,
        moe_router_group_topk=None,
        moe_router_fusion=False,
        moe_router_dtype="fp32",
        moe_router_enable_expert_bias=False,
        moe_router_topk_scaling_factor=1.0,  # the release's routed_scaling_factor
        moe_router_force_load_balancing=False,
        moe_router_force_biased=None,
    )
    obj = r.MistralLarge4TopKRouter.__new__(r.MistralLarge4TopKRouter)
    torch.nn.Module.__init__(obj)
    obj.router_replay = None
    r.MistralLarge4TopKRouter.__init__(obj, SimpleNamespace(**base))  # the release's settings build
    assert isinstance(obj.router_replay, r._ReferenceSelection)
    obj2 = r.MistralLarge4TopKRouter.__new__(r.MistralLarge4TopKRouter)
    torch.nn.Module.__init__(obj2)
    obj2.router_replay = None
    base_inits.clear()
    with pytest.raises(ValueError, match="expert groups") as err:
        r.MistralLarge4TopKRouter.__init__(obj2, SimpleNamespace(**{**base, **overrides}))
    # the message names the refused setting
    assert next(iter(overrides)) in str(err.value)
    # refused before Megatron's TopKRouter builds anything (weight, global RouterReplay)
    assert not base_inits


def test_routing_replay_records_the_reference_selection():
    """With moe_enable_routing_replay, Megatron's RouterReplay stays the hook; what it records (and
    selects with no action) is the reference's top-k, not the raw-logit top-k."""
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        _select_with_reference,
        reference_topk,
    )

    torch.manual_seed(0)
    scores = torch.randn(8, 16)
    replay = RouterReplay()

    def _not_called(*a, **k):
        raise AssertionError("raw-logit top-k must not be used")

    try:
        _select_with_reference(replay)
        want = reference_topk(scores, 2)
        got = replay.get_replay_topk(scores, 2, None, None, default_compute_topk=_not_called)
        assert torch.equal(got[1], want[1])
        replay.set_router_replay_action(RouterReplayAction.RECORD)
        got = replay.get_replay_topk(scores, 2, None, None, default_compute_topk=_not_called)
        assert torch.equal(got[1], want[1]) and torch.equal(replay.recorded_topk_idx, want[1])
        # idempotent, and a copy keeps the override with its own state
        import copy

        cls = type(replay)
        _select_with_reference(replay)
        assert type(replay) is cls and isinstance(replay, RouterReplay)
        twin = copy.deepcopy(replay)
        assert type(twin) is cls
        twin.get_replay_topk(scores, 2, None, None, default_compute_topk=_not_called)
        assert torch.equal(twin.recorded_topk_idx, want[1])
        # a pickle round trip keeps the override and the state
        import pickle

        back = pickle.loads(pickle.dumps(replay))
        assert type(back) is cls and torch.equal(back.recorded_topk_idx, want[1])
        assert back not in RouterReplay.global_router_replay_instances
        back.get_replay_topk(scores, 2, None, None, default_compute_topk=_not_called)
    finally:
        if replay in RouterReplay.global_router_replay_instances:
            RouterReplay.global_router_replay_instances.remove(replay)


def test_moe_layer_spec_uses_the_mistral_router():
    from types import SimpleNamespace

    from megatron.core.models.backends import LocalSpecProvider

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layer_specs import (
        get_mistral_large4_layer_spec,
    )
    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        MistralLarge4TopKRouter,
    )

    cfg = SimpleNamespace(num_moe_experts=8, moe_grouped_gemm=False)
    spec = get_mistral_large4_layer_spec(cfg, is_moe=True, backend=LocalSpecProvider())
    assert spec.submodules.mlp.keywords["submodules"].router is MistralLarge4TopKRouter


def test_moe_layer_spec_router_slot_in_a_module_spec_or_a_partial(monkeypatch):
    """get_mlp_module_spec_for_backend returns a functools.partial at the pinned Megatron and a
    ModuleSpec in other versions: the router is installed in either; a spec without a router slot
    gets the model's RuntimeError, not an AttributeError."""
    from types import SimpleNamespace

    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
    from megatron.core.transformer.spec_utils import ModuleSpec

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layer_specs as specs,
    )
    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        MistralLarge4TopKRouter,
    )

    cfg = SimpleNamespace(num_moe_experts=8, moe_grouped_gemm=False)
    monkeypatch.setattr(
        specs,
        "get_mlp_module_spec_for_backend",
        lambda **kw: ModuleSpec(module=MoELayer, submodules=MoESubmodules(experts=None)),
    )
    spec = specs.get_mistral_large4_layer_spec(cfg, is_moe=True, backend=LocalSpecProvider())
    assert spec.submodules.mlp.submodules.router is MistralLarge4TopKRouter
    monkeypatch.setattr(
        specs,
        "get_mlp_module_spec_for_backend",
        lambda **kw: ModuleSpec(module=MoELayer, submodules=object()),
    )
    with pytest.raises(RuntimeError, match="no router slot"):
        specs.get_mistral_large4_layer_spec(cfg, is_moe=True, backend=LocalSpecProvider())


def test_mistral_router_base_is_megatrons_topk_router():
    """The base is Megatron's own TopKRouter (not PrimusTopKRouter, which the primus_topk_router
    patch may bind to that name), and the patch's spec swap (TopKRouter by name) leaves it alone."""
    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        MistralLarge4TopKRouter,
    )

    (base,) = MistralLarge4TopKRouter.__bases__
    assert (base.__module__, base.__name__) == ("megatron.core.transformer.moe.router", "TopKRouter")
    assert MistralLarge4TopKRouter.__name__ != "TopKRouter"


def test_indexer_topk_follows_the_reference_op_order():
    """indexer_scores_topk_reference scores as MistralLarge4TextIndexer does (relu(q.k * d^-0.5) per head, heads
    reduced by a matmul with the weights) and selects the same keys; -1 where fewer keys are causal."""
    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        _causal_mask,
        indexer_scores_topk_reference,
    )

    torch.manual_seed(0)
    s, b, h, d, topk = 40, 2, 4, 16, 8
    q, k, w = torch.randn(s, b, h, d), torch.randn(s, b, d), torch.randn(s, b, h) * h**-0.5
    mask = _causal_mask(s, s, "cpu")
    scores, idx = indexer_scores_topk_reference(q, k, w, topk, mask=mask, softmax_scale=d**-0.5)
    # the reference's code, [B, S, H, D] layout
    qr, kr, wr = (x.transpose(0, 1) for x in (q, k, w))
    ref = F.relu(torch.matmul(qr, kr.transpose(-1, -2).unsqueeze(1)) * d**-0.5)
    ref = torch.matmul(wr.unsqueeze(-2), ref).squeeze(-2) + mask
    torch.testing.assert_close(scores, ref, rtol=0, atol=0)
    top, ref_idx = ref.topk(topk, dim=-1)
    assert torch.equal(idx, ref_idx.masked_fill(top == float("-inf"), -1))
    assert int((idx[:, 0] == -1).sum()) == b * (topk - 1)  # query 0 sees one key


def test_model_accepts_gpt_defaults_and_refuses_other_values():
    """GPTModel-style arguments: GPTModel's own defaults (what a generic provider passes) are
    accepted; any other value is refused before anything is built."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_model as mm,
    )

    def args_refused(**kw):
        obj = mm.MistralLarge4Model.__new__(mm.MistralLarge4Model)
        try:
            # fp16_lm_cross_entropy=True stops right after the argument check when it passes
            mm.MistralLarge4Model.__init__(
                obj, SimpleNamespace(), None, 8, 8, fp16_lm_cross_entropy=True, **kw
            )
        except TypeError as e:
            return str(e)
        except NotImplementedError:
            return None

    assert (
        args_refused(
            position_embedding_type="rope",
            rotary_percent=1.0,
            rotary_base=10000,
            rope_scaling=False,
            rope_scaling_factor=8.0,
            scatter_embedding_sequence_parallel=True,
            seq_len_interpolation_factor=None,
            mtp_block_spec=None,
        )
        is None
    )
    assert args_refused(position_embedding_type="yarn") is None
    assert "rotary_base" in args_refused(rotary_base=500000)
    assert "position_embedding_type" in args_refused(position_embedding_type="learned_absolute")
    assert "mtp_block_spec" in args_refused(mtp_block_spec=object())
    # defer_embedding_wgrad_compute is refused too (no output-layer buffers)
    obj = mm.MistralLarge4Model.__new__(mm.MistralLarge4Model)
    with pytest.raises(NotImplementedError, match="defer_embedding_wgrad_compute"):
        mm.MistralLarge4Model.__init__(obj, SimpleNamespace(defer_embedding_wgrad_compute=True), None, 8, 8)


def test_router_replay_hook_signatures_are_checked(monkeypatch):
    """The private Megatron hooks the router plugs into are checked: the pinned Megatron passes;
    a RouterReplay.get_replay_topk with another signature raises RuntimeError."""
    from megatron.core.transformer.moe.router_replay import RouterReplay

    from primus.backends.megatron.core.transformer.mistral_large4 import router as r

    r._check_replay_hook.cache_clear()
    r._check_replay_hook()  # the pinned Megatron

    def other(self, scores, topk, compute=None):
        return None

    monkeypatch.setattr(RouterReplay, "get_replay_topk", other)
    r._check_replay_hook.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="router replay hook changed"):
            r._check_replay_hook()
    finally:
        r._check_replay_hook.cache_clear()


def test_router_binding_is_checked_at_every_build(monkeypatch):
    """The routing-function binding check is not cached: a rebinding after a first check is caught."""
    from primus.backends.megatron.core.transformer.mistral_large4 import router as r

    r._check_routing_binding()
    r._check_routing_binding()
    monkeypatch.setattr(r._megatron_router, "topk_routing_with_score_function", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="rebound by another patch"):
        r._check_routing_binding()


@pytest.mark.parametrize(
    "key",
    [
        "moe_router_pre_softmax",
        "moe_router_fusion",
        "moe_router_enable_expert_bias",
        "moe_router_force_load_balancing",
        "moe_pad_expert_input_to_capacity",
    ],
)
def test_router_reads_boolean_keys_strictly(key, monkeypatch):
    """A false-like string (env-substituted) is not refused by truthiness and the router builds;
    'true' is refused; a typo raises the strict parser's error."""
    from types import SimpleNamespace

    from primus.backends.megatron.core.transformer.mistral_large4 import router as r
    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        MistralLarge4TopKRouter,
    )

    # Megatron's TopKRouter needs a full config and process groups: replaced, as in
    # test_router_refuses_expert_groups_and_other_scoring, so the refusal checks are what runs
    monkeypatch.setattr(r.TopKRouter, "__init__", lambda self, config, *a, **k: None)

    def cfg(value):
        base = dict(
            moe_router_score_function="softmax",
            moe_router_pre_softmax=False,
            moe_router_num_groups=None,
            moe_router_group_topk=None,
            moe_router_dtype="fp32",
        )
        base[key] = value
        return SimpleNamespace(**base)

    # a false-like string passes the refusal checks and the router is built with the reference
    # selection installed
    obj = MistralLarge4TopKRouter.__new__(MistralLarge4TopKRouter)
    torch.nn.Module.__init__(obj)
    obj.router_replay = None
    MistralLarge4TopKRouter.__init__(obj, cfg("false"))
    assert isinstance(obj.router_replay, r._ReferenceSelection)
    with pytest.raises(ValueError, match="refused setting"):
        MistralLarge4TopKRouter(cfg("true"))
    with pytest.raises(ValueError, match="is not a boolean"):
        MistralLarge4TopKRouter(cfg("ture"))


def test_reference_topk_needs_2d_logits():
    from primus.backends.megatron.core.transformer.mistral_large4.router import (
        reference_topk,
    )

    with pytest.raises(ValueError, match="tokens, experts"):
        reference_topk(torch.randn(2, 3, 8), 2)
