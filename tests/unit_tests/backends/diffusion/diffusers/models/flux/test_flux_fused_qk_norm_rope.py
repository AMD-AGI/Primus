###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Turbo ``dit_qk_norm_rope`` on the diffusers-path Flux attention (``primus_diffusion_flux.fused_qk_norm_rope``), CPU,
tiny model, with a fake Primus-Turbo.

The fake op is plain torch, written from the documented semantics of the Turbo op (``ref_op``: per-head RMSNorm with a
weight, bias add, interleaved RoPE from the first copy of each table angle, text stream first, v copied). Defended here:

* the convention: that arithmetic equals diffusers' own (``torch.nn.RMSNorm`` + ``apply_rotary_emb`` on the tables of
  ``FluxPosEmbed``), on random tensors in fp32, so a wrong pairing (interleaved vs half-split) or table layout fails;
* the layout mapping: the processor hands the op the projection output itself (``[B, S, 3 * H * D]`` bshd, no chunk, no
  copy), the norm weights and the bias as the parameters, and the tables as given;
* wiring: which attentions are switched, that outputs and every gradient match the stock processor, that the key off
  leaves the model stock, and that what cannot be honoured is refused with a message;
* tracing: ``torch.compile(fullgraph=True)`` over the processor and a ``register_fake`` custom op on fake tensors.

The real kernel is not run here: on a GPU, compare the outputs and gradients with the unfused model and confirm in a
trace that the op ran.
"""

import copy
import sys

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

import torch.nn.functional as F  # noqa: E402
from diffusers.models.transformers.transformer_flux import (  # noqa: E402
    FluxAttnProcessor,
    FluxPosEmbed,
    apply_rotary_emb,
)

from primus.backends.diffusion.diffusers import models, options  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import fused_forwards, fused_ops
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_qk_norm_rope as qk,
)
from primus.backends.diffusion.diffusers.models.flux import fused_qkv
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    test_flux_fused_ops as fo,
)

FLUX = "primus_diffusion_flux"
CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 2}
D = CFG["attention_head_dim"]  # 16
H = CFG["num_attention_heads"]  # 2
AXES = list(CFG["axes_dims_rope"])  # [4, 6, 6]


def flux(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**CFG)


# ---- the reference op: documented semantics of Turbo's dit_qk_norm_rope, in plain torch -------------------------------


def _norm_rope(x, w, cos, sin, eps, round_normed, rope):
    """``x`` ``[B, S, H, D]`` -> normalized with ``w`` and rotated, in the dtype of ``x`` (fp32 arithmetic)."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    if round_normed:
        y = y.to(x.dtype).float()
    half = y.shape[-1] // 2
    if rope == "interleaved":
        a, b = y[..., 0::2], y[..., 1::2]
        c, s = cos[:, 0::2], sin[:, 0::2]  # the first copy of each pair's angle
    else:
        a, b = y[..., :half], y[..., half:]
        c, s = cos[:, :half], sin[:, :half]
    c, s = c[None, :, None, :].float(), s[None, :, None, :].float()
    ya, yb = a * c - b * s, b * c + a * s
    out = torch.stack([ya, yb], -1).flatten(-2) if rope == "interleaved" else torch.cat([ya, yb], -1)
    return out.to(x.dtype)


class RefOp:
    """``dit_qk_norm_rope`` for the one form the processor uses (``bshd``, two tensors for two streams, v copied)."""

    def __init__(self):
        self.calls = []

    def __deepcopy__(self, memo):  # Turbo's op is a function, which a deepcopy of a model shares
        return self

    def __call__(
        self, qkv, w_q, w_k, cos, sin, eps=1e-6, *, layout="sbhd", txt_qkv=None, w_txt_q=None, w_txt_k=None,
        txt_seq_len=0, rope="interleaved", round_normed=True, v_out="copy", bias=None, txt_bias=None,
    ):  # fmt: skip
        self.calls.append(
            dict(qkv=qkv, w_q=w_q, w_k=w_k, cos=cos, sin=sin, eps=eps, layout=layout, txt_qkv=txt_qkv, rope=rope,
                 round_normed=round_normed, v_out=v_out, bias=bias, txt_bias=txt_bias, w_txt_q=w_txt_q, w_txt_k=w_txt_k)
        )  # fmt: skip
        assert layout == "bshd" and txt_seq_len == 0 and v_out == "copy"
        streams = ([(txt_qkv, w_txt_q, w_txt_k, txt_bias)] if txt_qkv is not None else []) + [
            (qkv, w_q, w_k, bias)
        ]
        qs, ks, vs = [], [], []
        for x, wq, wk, b in streams:
            if b is not None:
                x = x + b
                if round_normed:
                    x = x.to(qkv.dtype)
            batch, seq, width = x.shape
            hd = width // 3
            heads = hd // wq.shape[0]
            q, k, v = (
                x[..., i * hd : (i + 1) * hd].reshape(batch, seq, heads, wq.shape[0]) for i in range(3)
            )
            qs.append(q), ks.append(k), vs.append(v)
        q, k, v = (torch.cat(t, dim=1) for t in (qs, ks, vs))
        # one table row per joint position, text first; each stream's norm weights
        joint = []
        off = 0
        for (x, wq, wk, _), q_, k_ in zip(streams, qs, ks):
            s = q_.shape[1]
            joint.append((_norm_rope(q_, wq, cos[off : off + s], sin[off : off + s], eps, round_normed, rope),
                          _norm_rope(k_, wk, cos[off : off + s], sin[off : off + s], eps, round_normed, rope)))  # fmt: skip
            off += s
        q_out = torch.cat([j[0] for j in joint], dim=1)
        k_out = torch.cat([j[1] for j in joint], dim=1)
        return q_out, k_out, v.contiguous()


def tables(s_total, dtype=torch.float32, seed=0):
    """diffusers' own RoPE tables for ``s_total`` joint positions: ``(cos, sin)`` ``[s_total, D]``, each angle twice."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.zeros(s_total), torch.randint(0, 8, (s_total,), generator=g).float(),
                       torch.randint(0, 8, (s_total,), generator=g).float()], -1)  # fmt: skip
    cos, sin = FluxPosEmbed(theta=10000, axes_dim=AXES)(ids)
    return cos.to(dtype), sin.to(dtype)


# ---- the convention: reference arithmetic == diffusers' ---------------------------------------------------------------


def diffusers_unfused(q, k, w_q, w_k, cos, sin, eps):
    """What the stock processor does to ``q`` / ``k`` ``[B, S, H, D]``: RMSNorm module, then ``apply_rotary_emb``."""
    nq, nk = torch.nn.RMSNorm(D, eps=eps), torch.nn.RMSNorm(D, eps=eps)
    nq.weight.data, nk.weight.data = w_q.clone(), w_k.clone()
    return (
        apply_rotary_emb(nq(q), (cos, sin), sequence_dim=1),
        apply_rotary_emb(nk(k), (cos, sin), sequence_dim=1),
    )


def test_tables_hold_each_pair_angle_twice():
    """The op reads the first copy of each angle; diffusers' tables carry it twice (repeat_interleave)."""
    cos, sin = tables(24)
    assert torch.equal(cos[:, 0::2], cos[:, 1::2]) and torch.equal(sin[:, 0::2], sin[:, 1::2])
    assert cos.dtype == torch.float32 and cos.shape == (24, D) and cos.is_contiguous()


@pytest.mark.parametrize("eps", [1e-6, torch.finfo(torch.float32).eps])
def test_reference_arithmetic_equals_diffusers_in_fp32(eps):
    g = torch.Generator().manual_seed(7)
    b, s = 3, 11
    x = torch.randn(b, s, 3 * H * D, generator=g)
    w_q, w_k = torch.randn(D, generator=g) + 1, torch.randn(D, generator=g) + 1
    cos, sin = tables(s)
    q, k, v = RefOp()(x, w_q, w_k, cos, sin, eps, layout="bshd")
    xq, xk, xv = (c.reshape(b, s, H, D) for c in x.chunk(3, dim=-1))  # diffusers' chunk(3) + unflatten
    want_q, want_k = diffusers_unfused(xq, xk, w_q, w_k, cos, sin, eps)
    torch.testing.assert_close(q, want_q, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(k, want_k, rtol=1e-5, atol=1e-6)
    assert torch.equal(v, xv)


def test_reference_equals_diffusers_with_a_bias_and_two_streams():
    g = torch.Generator().manual_seed(8)
    b, s_txt, s_img = 2, 5, 9
    xi, xt = torch.randn(b, s_img, 3 * H * D, generator=g), torch.randn(b, s_txt, 3 * H * D, generator=g)
    bi, bt = torch.randn(3 * H * D, generator=g), torch.randn(3 * H * D, generator=g)
    wi = [torch.randn(D, generator=g) + 1 for _ in range(2)]
    wt = [torch.randn(D, generator=g) + 1 for _ in range(2)]
    cos, sin = tables(s_txt + s_img)
    q, k, v = RefOp()(xi, *wi, cos, sin, 1e-6, layout="bshd", txt_qkv=xt, w_txt_q=wt[0], w_txt_k=wt[1],
                      bias=bi, txt_bias=bt)  # fmt: skip
    # diffusers: per stream chunk + RMSNorm, cat (text first), then RoPE on the joint sequence
    pieces = []
    for x, bias_, (wq, wk) in ((xt, bt, wt), (xi, bi, wi)):
        cq, ck, cv = (c.reshape(b, -1, H, D) for c in (x + bias_).chunk(3, dim=-1))
        pieces.append((torch.nn.RMSNorm(D, eps=1e-6), torch.nn.RMSNorm(D, eps=1e-6), cq, ck, cv, wq, wk))
    for nq, nk, _, _, _, wq, wk in pieces:
        nq.weight.data, nk.weight.data = wq.clone(), wk.clone()
    nq_cat = torch.cat([p[0](p[2]) for p in pieces], 1)
    nk_cat = torch.cat([p[1](p[3]) for p in pieces], 1)
    v_cat = torch.cat([p[4] for p in pieces], 1)
    torch.testing.assert_close(q, apply_rotary_emb(nq_cat, (cos, sin), sequence_dim=1), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(k, apply_rotary_emb(nk_cat, (cos, sin), sequence_dim=1), rtol=1e-5, atol=1e-6)
    assert torch.equal(v, v_cat)


def test_half_split_rope_is_not_diffusers_convention():
    """Negative control: the op's other pairing differs from diffusers' by far more than rounding."""
    g = torch.Generator().manual_seed(9)
    x = torch.randn(2, 7, 3 * H * D, generator=g)
    w = torch.ones(D)
    cos, sin = tables(7)
    q_half, _, _ = RefOp()(x, w, w, cos, sin, 1e-6, layout="bshd", rope="half")
    q_ilv, _, _ = RefOp()(x, w, w, cos, sin, 1e-6, layout="bshd", rope="interleaved")
    assert (q_half - q_ilv).abs().max() > 0.1
    want, _ = diffusers_unfused(*(c.reshape(2, 7, H, D) for c in x.chunk(3, -1)[:2]), w, w, cos, sin, 1e-6)
    torch.testing.assert_close(q_ilv, want, rtol=1e-5, atol=1e-6)
    assert (q_half - want).abs().max() > 0.1


def test_bf16_reference_is_within_rounding_of_diffusers():
    g = torch.Generator().manual_seed(10)
    x = torch.randn(2, 8, 3 * H * D, generator=g).bfloat16()
    w = (torch.randn(D, generator=g) + 1).bfloat16()
    cos, sin = tables(8)
    q, k, _ = RefOp()(x, w, w, cos, sin, 1e-6, layout="bshd")
    want_q, want_k = diffusers_unfused(
        *(c.reshape(2, 8, H, D) for c in x.chunk(3, -1)[:2]), w, w, cos, sin, 1e-6
    )
    assert q.dtype == torch.bfloat16
    torch.testing.assert_close(q.float(), want_q.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k.float(), want_k.float(), rtol=2e-2, atol=2e-2)


# ---- fake Turbo fixture ----------------------------------------------------------------------------------------


@pytest.fixture
def ref_turbo(monkeypatch):
    """A fake ``primus_turbo`` whose ops module has ``dit_qk_norm_rope`` = :class:`RefOp`; returns that op."""
    fo.fake_turbo(monkeypatch, ops=())
    op = RefOp()
    sys.modules["primus_turbo.pytorch.ops"].dit_qk_norm_rope = op
    return op


def fused_model(seed=0, **use):
    model = flux(seed)
    model.fuse_qkv_for_training()
    model.use_fused_ops(qk_norm_rope=True, **use)
    return model


def stock_fused_model(seed=0):
    """The same weights with fused projections and no op: diffusers' own packed path (the reference)."""
    model = flux(seed)
    model.fuse_qkv_for_training()
    return model


def run(model, seed=0):
    latents, t, cond = tm.flux_batch(seed=seed)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}


# ---- options, hook, default path --------------------------------------------------------------------------------------


def test_keys_declared_off_by_default(fresh_options):
    options.load({})
    assert fused_ops.requested() == {
        "gelu": False,
        "adaln": False,
        "adaln_dual": False,
    }  # the block keys, unchanged
    assert qk.option() is False and fused_ops.any_requested() is False
    options.load({FLUX: {"fused_qk_norm_rope": True, "fused_qk_norm_rope_tables": "bfloat16"}})
    options.validate()  # both keys are declared
    assert qk.option() is True and fused_ops.any_requested() is True
    assert qk.table_dtype_name() == "bfloat16"
    options.load({FLUX: {"fused_qk_norm_rope": True}})
    assert qk.table_dtype_name() == "float32"
    options.load({FLUX: {"fused_qk_norm_rope_tables": "float16"}})
    with pytest.raises(ValueError, match="fused_qk_norm_rope_tables must be one of"):
        qk.table_dtype_name()


def test_off_leaves_every_processor_stock(fresh_options):
    options.load({})
    model = flux()
    assert all(type(a.processor) is FluxAttnProcessor for _, a in fused_qkv.attentions(model))
    assert not any(qk.is_enabled(a) for _, a in fused_qkv.attentions(model))
    assert fused_ops.FusedOpsBuildHook().applies(model, None) is False


def test_block_keys_are_unaffected_by_the_new_parameter(monkeypatch):
    calls = fo.fake_turbo(monkeypatch)
    monkeypatch.setattr(
        fused_forwards, "fusable", lambda x, lin, tanh: tanh and fused_forwards.is_plain_linear(lin)
    )
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    model = flux()
    assert model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True) == {
        "feed_forward": 4,
        "single_block": 2,
        "dual_block": 2,
    }
    assert all(type(a.processor) is FluxAttnProcessor for _, a in fused_qkv.attentions(model))
    assert calls["linear_gelu"] == 0  # nothing ran yet


def test_hook_applies_with_only_the_new_key(fresh_options, ref_turbo):
    models.load_all(strict=True)
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    options.load({FLUX: {"fused_qkv": True, "fused_qk_norm_rope": True}})
    model = flux()
    model.fuse_qkv_for_training()
    assert hook.applies(model, None) is True
    hook.apply(model, None)
    assert all(qk.is_enabled(a) for _, a in fused_qkv.attentions(model))
    assert not any(
        fused_ops.is_bound(b) for b in list(model.transformer_blocks) + list(model.single_transformer_blocks)
    )


# ---- switching, counts, numerics --------------------------------------------------------------------------------------


def test_swap_replaces_processors_of_all_attentions_only(ref_turbo):
    stock = FluxAttnProcessor.__call__
    model = flux()
    model.fuse_qkv_for_training()
    counts = model.use_fused_ops(qk_norm_rope=True)
    assert counts == {"attention": 4}  # 2 double + 2 single (19 + 38 = 57 at full size)
    for _, attn in fused_qkv.attentions(model):
        assert type(attn.processor) is qk.QKNormRopeAttnProcessor and isinstance(
            attn.processor, FluxAttnProcessor
        )
        assert attn.processor.op is ref_turbo and attn.processor.table_dtype == torch.float32
    assert (
        FluxAttnProcessor.__call__ is stock
    )  # diffusers' class untouched: another model keeps the stock processor
    assert type(flux().transformer_blocks[0].attn.processor) is FluxAttnProcessor


def test_outputs_and_gradients_match_diffusers_packed_path_and_the_op_ran(ref_turbo):
    want = run(stock_fused_model(seed=1))
    model = fused_model(seed=1)
    got = run(model)
    assert len(ref_turbo.calls) == 4  # one op call per attention per forward: 2 double + 2 single
    assert (
        sum(1 for c in ref_turbo.calls if c["txt_qkv"] is not None) == 2
    )  # the double blocks pass a text stream
    torch.testing.assert_close(got[0], want[0], rtol=1e-4, atol=1e-6)
    assert set(got[1]) == set(want[1]) and len(got[1]) > 40
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, rtol=1e-3, atol=1e-5, msg=name)


def test_composes_with_the_other_fused_keys(monkeypatch):
    calls = fo.fake_turbo(monkeypatch)
    op = RefOp()
    sys.modules["primus_turbo.pytorch.ops"].dit_qk_norm_rope = op
    monkeypatch.setattr(
        fused_forwards, "fusable", lambda x, lin, tanh: tanh and fused_forwards.is_plain_linear(lin)
    )
    monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    # block keys need plain linears: with fused_qkv the q/k/v are plain too (the MLP linears are what linear_gelu takes)
    want = run(stock_fused_model(seed=2))
    model = flux(2)
    model.fuse_qkv_for_training()
    counts = model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True, qk_norm_rope=True)
    assert counts == {"feed_forward": 4, "single_block": 2, "dual_block": 2, "attention": 4}
    got = run(model)
    assert len(op.calls) == 4 and calls["gated_residual_adaln"] == 2 and calls["linear_gelu"] == 6
    torch.testing.assert_close(got[0], want[0], rtol=1e-4, atol=1e-6)
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, rtol=1e-3, atol=1e-5, msg=name)


def test_call_counts_are_reported(ref_turbo):
    fused_forwards.reset_counts()
    model = fused_model(seed=3)
    model.predict(*tm.flux_batch())
    assert fused_forwards.call_counts() == {"dit_qk_norm_rope": 4}


def test_deepcopy_keeps_the_op_and_independent_weights(ref_turbo):
    model = fused_model(seed=4)
    clone = copy.deepcopy(model)
    assert clone.transformer_blocks[0].attn.processor.op is ref_turbo  # a function: shared, not copied
    with torch.no_grad():
        clone.transformer_blocks[0].attn.to_qkv.weight.add_(1.0)
    latents, t, cond = tm.flux_batch()
    assert not torch.equal(clone.predict(latents, t, cond), model.predict(latents, t, cond))


# ---- layout mapping: the op gets the projection output itself, no copy ------------------------------------------------


def test_the_op_is_handed_the_fused_layout_without_a_copy(ref_turbo):
    model = fused_model(seed=5)
    block, single = model.transformer_blocks[0], model.single_transformer_blocks[0]
    g = torch.Generator().manual_seed(1)
    b, s_txt, s_img = 2, 6, 16
    hidden, enc = torch.randn(b, s_img, 32, generator=g), torch.randn(b, s_txt, 32, generator=g)
    rot = tables(s_txt + s_img)
    block.attn(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)
    call = ref_turbo.calls[-1]
    attn = block.attn
    width = 3 * H * D
    for x, src, bias, prefix in (
        (call["qkv"], hidden, attn.to_qkv, ""),
        (call["txt_qkv"], enc, attn.to_added_qkv, "txt"),
    ):
        assert (
            x.shape == (b, src.shape[1], width)
            and x.is_contiguous()
            and x._base is None
            and x.storage_offset() == 0
        )
        torch.testing.assert_close(x, F.linear(src, bias.weight))  # the GEMM output, bias NOT added
    assert call["layout"] == "bshd" and call["rope"] == "interleaved" and call["round_normed"] is False
    assert call["v_out"] == "copy" and call["eps"] == 1e-6
    assert (
        call["bias"] is attn.to_qkv.bias and call["txt_bias"] is attn.to_added_qkv.bias
    )  # the parameters, not copies
    assert call["w_q"] is attn.norm_q.weight and call["w_k"] is attn.norm_k.weight
    assert call["w_txt_q"] is attn.norm_added_q.weight and call["w_txt_k"] is attn.norm_added_k.weight
    assert call["cos"] is rot[0] and call["sin"] is rot[1]  # fp32 tables as given: no cast, no copy
    # the single block: one joint tensor, no text stream
    joint = torch.randn(b, s_txt + s_img, 32, generator=g)
    single.attn(hidden_states=joint, image_rotary_emb=rot)
    call = ref_turbo.calls[-1]
    assert call["txt_qkv"] is None and call["txt_bias"] is None and call["w_txt_q"] is None
    assert call["qkv"].shape == (b, s_txt + s_img, width) and call["qkv"]._base is None


def test_bf16_tables_are_cast_once_and_the_option_is_carried(ref_turbo):
    model = flux()
    model.fuse_qkv_for_training()
    options.load({FLUX: {"fused_qk_norm_rope_tables": "bfloat16"}})
    try:
        model.use_fused_ops(qk_norm_rope=True)
    finally:
        options.reset_for_tests()
    attn = model.transformer_blocks[0].attn
    assert attn.processor.table_dtype == torch.bfloat16
    rot = tables(22)
    g = torch.Generator().manual_seed(2)
    attn(hidden_states=torch.randn(2, 16, 32, generator=g), encoder_hidden_states=torch.randn(2, 6, 32, generator=g),
         image_rotary_emb=rot)  # fmt: skip
    call = ref_turbo.calls[-1]
    assert call["cos"].dtype == torch.bfloat16 and call["sin"].dtype == torch.bfloat16
    assert call["cos"].shape == rot[0].shape and call["cos"].is_contiguous()


def test_attention_backend_of_the_replaced_processor_is_carried_over(ref_turbo):
    model = flux()
    model.fuse_qkv_for_training()
    for _, attn in fused_qkv.attentions(model):
        attn.processor._attention_backend = (
            "flash"  # what the attention build hook (order 100) sets per instance
        )
    model.use_fused_ops(qk_norm_rope=True)
    assert all(a.processor._attention_backend == "flash" for _, a in fused_qkv.attentions(model))


# ---- refusals ---------------------------------------------------------------------------------------------------------


def test_fused_qkv_off_is_refused(ref_turbo):
    model = flux()
    with pytest.raises(ValueError, match="needs primus_diffusion_flux.fused_qkv"):
        model.use_fused_ops(qk_norm_rope=True)
    assert all(type(a.processor) is FluxAttnProcessor for _, a in fused_qkv.attentions(model))


def test_turbo_without_the_op_or_not_importable_is_refused(monkeypatch):
    fo.fake_turbo(monkeypatch, ops=())
    model = flux()
    model.fuse_qkv_for_training()
    with pytest.raises(ValueError, match="has no dit_qk_norm_rope"):
        model.use_fused_ops(qk_norm_rope=True)
    assert not any(qk.is_enabled(a) for _, a in fused_qkv.attentions(model))  # never half-applied
    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ValueError, match="Primus-Turbo is not importable"):
        model.use_fused_ops(qk_norm_rope=True)


def test_other_diffusers_processor_source_is_refused(ref_turbo, monkeypatch):
    model = flux()
    model.fuse_qkv_for_training()
    monkeypatch.setattr(fused_forwards, "digest", lambda fn: "not-the-pinned-digest")
    with pytest.raises(ValueError, match="FluxAttnProcessor.__call__, which differs"):
        model.use_fused_ops(qk_norm_rope=True)
    assert not any(qk.is_enabled(a) for _, a in fused_qkv.attentions(model))


def test_the_pinned_digest_is_the_installed_processors():
    assert (
        qk.pinned_digest() == qk.PROCESSOR_DIGEST
    )  # a diffusers bump fails here, with the block-forward digests


def test_already_replaced_or_foreign_processor_is_refused(ref_turbo):
    model = fused_model()
    with pytest.raises(ValueError, match="already replaced"):
        model.use_fused_ops(qk_norm_rope=True)

    class Other(FluxAttnProcessor):
        pass

    model = flux()
    model.fuse_qkv_for_training()
    model.single_transformer_blocks[1].attn.set_processor(Other())
    with pytest.raises(
        ValueError, match="single_transformer_blocks\\[1\\].attn has the attention processor Other"
    ):
        model.use_fused_ops(qk_norm_rope=True)


def test_norm_that_is_not_a_weighted_rmsnorm_or_eps_that_differ_is_refused(ref_turbo):
    model = flux()
    model.fuse_qkv_for_training()
    model.transformer_blocks[0].attn.norm_added_k = torch.nn.RMSNorm(D, eps=1e-6, elementwise_affine=False)
    with pytest.raises(
        ValueError, match="norm_added_k is not a torch.nn.RMSNorm over head_dim with a weight"
    ):
        model.use_fused_ops(qk_norm_rope=True)
    model = flux()
    model.fuse_qkv_for_training()
    model.single_transformer_blocks[0].attn.norm_k.eps = 1e-5
    with pytest.raises(ValueError, match="different eps values"):
        model.use_fused_ops(qk_norm_rope=True)
    # eps=None is the native behaviour: the fp32 machine epsilon, one value for every norm
    model = flux()
    model.fuse_qkv_for_training()
    model.set_qk_norm_eps(None)
    assert model.use_fused_ops(qk_norm_rope=True) == {"attention": 4}
    run(model)
    assert {c["eps"] for c in ref_turbo.calls} == {torch.finfo(torch.float32).eps}


def test_head_dim_the_op_does_not_take_is_refused(ref_turbo):
    model = flux()
    model.fuse_qkv_for_training()
    model.transformer_blocks[0].attn.head_dim = 24
    with pytest.raises(ValueError, match="head_dim 24; the op takes a power of two in \\[16, 256\\]"):
        model.use_fused_ops(qk_norm_rope=True)


def test_quantized_wrapped_or_hooked_projection_is_refused(ref_turbo):
    class Wrapped(torch.nn.Linear):
        pass

    model = flux()
    model.fuse_qkv_for_training()
    lin = model.single_transformer_blocks[0].attn.to_qkv
    model.single_transformer_blocks[0].attn.to_qkv = Wrapped(lin.in_features, lin.out_features)
    with pytest.raises(ValueError, match="to_qkv is Wrapped, not a plain nn.Linear"):
        model.use_fused_ops(qk_norm_rope=True)
    model = flux()
    model.fuse_qkv_for_training()
    model.transformer_blocks[0].attn.to_added_qkv.register_forward_hook(lambda m, i, o: o)
    with pytest.raises(ValueError, match="has a forward hook"):
        model.use_fused_ops(qk_norm_rope=True)


def test_build_hook_refuses_lora_and_other_quantized_precisions(fresh_options, ref_turbo):
    hook = next(h for h in extension_points.model_build_hooks if h.name == "flux_fused_ops")
    options.load({FLUX: {"fused_qk_norm_rope": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="not supported with LoRA"):
        hook.apply(flux(), None)
    options.load({FLUX: {"fused_qk_norm_rope": True}, "primus_diffusion_precision": {"linear": "fp8"}})
    with pytest.raises(ValueError, match="quantized precision"):
        hook.apply(flux(), None)


def test_run_time_refusals_dtype_context_parallelism_and_missing_tables(ref_turbo):
    model = fused_model()
    attn = model.transformer_blocks[0].attn
    rot = tables(22)
    hidden, enc = torch.randn(2, 16, 32), torch.randn(2, 6, 32)
    with pytest.raises(ValueError, match="needs the RoPE tables"):
        attn(hidden_states=hidden, encoder_hidden_states=enc)
    with pytest.raises(ValueError, match="needs encoder_hidden_states"):
        attn(hidden_states=hidden, image_rotary_emb=rot)
    attn.processor._parallel_config = object()
    with pytest.raises(ValueError, match="not supported with context parallelism"):
        attn(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)
    attn.processor._parallel_config = None
    # a norm weight that is not the activation dtype: refused, not cast (projections bf16, norm weights still fp32)
    attn.to_qkv.to(torch.bfloat16)
    attn.to_added_qkv.to(torch.bfloat16)
    with pytest.raises(
        ValueError, match=r"q norm weight is torch.float32 but the projection output is torch.bfloat16"
    ):
        attn(hidden_states=hidden.bfloat16(), encoder_hidden_states=enc.bfloat16(), image_rotary_emb=rot)
    # a projection that is neither plain nor the MXFP6 one
    attn.to_qkv = torch.nn.Sequential(torch.nn.Linear(32, 96))
    with pytest.raises(ValueError, match="the q/k/v projection is Sequential"):
        attn(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)


def test_fp32_master_weights_are_cast_to_the_autocast_dtype_for_the_op(monkeypatch):
    """Under bf16 autocast over fp32 master weights the norm weights and the bias are cast to bf16 for the op (the gradient
    returns to the fp32 parameter); without autocast the same mismatch is refused (``fused_qk_norm_rope`` module docstring).
    """
    from types import SimpleNamespace

    qkv = torch.randn(2, 4, 6).bfloat16()
    w_q = torch.nn.Parameter(torch.rand(3) + 0.5)
    w_k = torch.nn.Parameter(torch.rand(3) + 0.5)
    bias = torch.nn.Parameter(torch.randn(6))
    norms = SimpleNamespace(weight=w_q), SimpleNamespace(weight=w_k)
    with pytest.raises(
        ValueError, match="q norm weight is torch.float32 but the projection output is torch.bfloat16"
    ):
        qk._op_dtypes(qkv, bias, *norms, "")
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type=None: True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type: torch.bfloat16)
    got_q, got_k, got_bias = qk._op_dtypes(qkv, bias, *norms, "")
    assert [t.dtype for t in (got_q, got_k, got_bias)] == [torch.bfloat16] * 3
    torch.testing.assert_close(got_q.float(), w_q.detach().bfloat16().float())
    (got_q.float().sum() + got_bias.float().sum()).backward()
    assert w_q.grad is not None and w_q.grad.dtype == torch.float32 and bias.grad.dtype == torch.float32
    # an autocast dtype that is not the projection's dtype does not license the cast: refused as before
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type: torch.float16)
    with pytest.raises(ValueError, match="but the projection output is torch.bfloat16"):
        qk._op_dtypes(qkv, bias, *norms, "")


# ``fused_attn_out_bias`` (the double blocks' out-projection biases inside ``gated_residual_adaln``) is refused the same way; its test sits
# here with the other trainer-setup tests of this module (importing the trainer imports the real Primus-Turbo; the collection order does
# not matter to ``test_flux_fused_ops::test_turbo_shape_predicate_is_used_only_when_exported_publicly``)
@pytest.mark.parametrize("key", ["fused_qk_norm_rope", "fused_attn_out_bias"])
def test_trainer_setup_refuses_the_key_with_context_tensor_pipeline_parallelism_and_lora(fresh_options, key):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    options.load({FLUX: {key: True}})
    with pytest.raises(ValueError, match=f"{key} is not supported with context parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=2))
    for axis, name in (("tp_size", "tensor"), ("pp_size", "pipeline")):
        with pytest.raises(ValueError, match=f"{key} is not supported with {name} parallelism"):
            DiffusersTrainer._validate_run_options(_trainer_args(**{axis: 2}))
    DiffusersTrainer._validate_run_options(_trainer_args())  # the default layout passes
    options.load({FLUX: {key: True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match=f"{key} is not supported with LoRA"):
        DiffusersTrainer._validate_run_options(_trainer_args())


def test_trainer_setup_refuses_the_tables_key_without_the_main_key(fresh_options):
    """``fused_qk_norm_rope_tables`` is read only with ``fused_qk_norm_rope`` on: set alone it would be ignored."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    message = "fused_qk_norm_rope_tables is set but primus_diffusion_flux.fused_qk_norm_rope is off"
    for flux_options in (
        {"fused_qk_norm_rope_tables": "bfloat16"},
        {"fused_qk_norm_rope": False, "fused_qk_norm_rope_tables": "float32"},
        {"fused_qk_norm_rope": "false", "fused_qk_norm_rope_tables": "bfloat16"},
    ):
        options.load({FLUX: flux_options})
        with pytest.raises(ValueError, match=message):
            DiffusersTrainer._validate_run_options(_trainer_args())
    options.load({FLUX: {"fused_qk_norm_rope": True, "fused_qk_norm_rope_tables": "bfloat16"}})
    DiffusersTrainer._validate_run_options(_trainer_args())  # both keys: passes
    options.load({FLUX: {"fused_qk_norm_rope_tables": "  "}})
    DiffusersTrainer._validate_run_options(_trainer_args())  # blank is unset
    options.load({})
    DiffusersTrainer._validate_run_options(_trainer_args())  # neither key: passes


# ---- the projection without its bias --------------------------------------------------------------------------------


def test_project_without_bias_of_a_plain_linear():
    lin = torch.nn.Linear(256, 768)
    x = torch.randn(2, 128, 256)
    out, bias = qk.project_without_bias(lin, x)
    assert bias is lin.bias
    torch.testing.assert_close(out, F.linear(x, lin.weight))  # no bias in it
    torch.testing.assert_close(out + bias, lin(x))


# ---- tracing: fullgraph compile of the processor, and a register_fake custom op on fake tensors ----------------------------


def attn_pair(seed=0):
    """``(stock attention, fused attention)`` of the first double block, same weights, fused projections, fp32."""
    stock = stock_fused_model(seed).transformer_blocks[0].attn
    fused = copy.deepcopy(stock)
    op = RefOp()
    fused.set_processor(qk.QKNormRopeAttnProcessor(op))
    return stock, fused, op


def test_fullgraph_compile_forward_and_backward_match_eager(ref_turbo):
    _, fused, _ = attn_pair(6)
    g = torch.Generator().manual_seed(3)
    hidden = torch.randn(2, 16, 32, generator=g, requires_grad=True)
    enc = torch.randn(2, 6, 32, generator=g, requires_grad=True)
    rot = tables(22)

    def step(module):
        for p in fused.parameters():
            p.grad = None
        hidden.grad = enc.grad = None
        out_h, out_e = module(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)
        (out_h.pow(2).sum() + out_e.pow(2).sum()).backward()
        return (
            out_h.detach(),
            out_e.detach(),
            hidden.grad.clone(),
            enc.grad.clone(),
            {n: p.grad.clone() for n, p in fused.named_parameters()},
        )

    want = step(fused)
    torch._dynamo.reset()
    compiled = torch.compile(
        fused, backend="aot_eager", fullgraph=True
    )  # a graph break in the processor raises
    got = step(compiled)
    for a, b in zip(got[:4], want[:4]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    for name, grad in want[4].items():
        torch.testing.assert_close(got[4][name], grad, rtol=1e-4, atol=1e-6, msg=name)


def make_custom_op():
    """``dit_qk_norm_rope``-shaped custom op with a CPU kernel (the reference) and a ``register_fake``, like Turbo's: the
    public Turbo function wraps the registered operator, so the wrapper below does too."""
    name = "primus_qkrope_test::dit_qk_norm_rope"
    if not hasattr(torch.ops.primus_qkrope_test, "dit_qk_norm_rope"):

        @torch.library.custom_op(name, mutates_args=())
        def op(qkv: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               txt_qkv: torch.Tensor, w_txt_q: torch.Tensor, w_txt_k: torch.Tensor, bias: torch.Tensor,
               txt_bias: torch.Tensor, eps: float) -> list[torch.Tensor]:  # fmt: skip
            return list(RefOp()(qkv, w_q, w_k, cos, sin, eps, layout="bshd", txt_qkv=txt_qkv, w_txt_q=w_txt_q,
                                w_txt_k=w_txt_k, bias=bias, txt_bias=txt_bias))  # fmt: skip

        @op.register_fake
        def _(qkv, w_q, w_k, cos, sin, txt_qkv, w_txt_q, w_txt_k, bias, txt_bias, eps):
            b, s_img, width = qkv.shape
            s_out = s_img + txt_qkv.shape[1]
            shape = (b, s_out, width // 3 // w_q.shape[0], w_q.shape[0])
            return [qkv.new_empty(shape) for _ in range(3)]

    def public(qkv, w_q, w_k, cos, sin, eps=1e-6, *, txt_qkv=None, w_txt_q=None, w_txt_k=None, bias=None,
               txt_bias=None, **_):  # fmt: skip
        q, k, v = torch.ops.primus_qkrope_test.dit_qk_norm_rope(
            qkv, w_q, w_k, cos, sin, txt_qkv, w_txt_q, w_txt_k, bias, txt_bias, eps
        )
        return q, k, v

    return public


def test_register_fake_custom_op_traces_on_fake_tensors(ref_turbo):
    from torch._subclasses.fake_tensor import FakeTensorMode

    public = make_custom_op()
    _, fused, _ = attn_pair(7)
    fused.set_processor(qk.QKNormRopeAttnProcessor(public))
    b, s_txt, s_img = 2, 6, 16
    mode = FakeTensorMode(allow_non_fake_inputs=True)
    with mode, torch.no_grad():
        hidden, enc = torch.empty(b, s_img, 32), torch.empty(b, s_txt, 32)
        rot = tuple(t.clone() for t in tables(s_txt + s_img))
        out_h, out_e = fused(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)
    assert out_h.shape == (b, s_img, 32) and out_e.shape == (b, s_txt, 32)
    assert type(out_h).__name__ == "FakeTensor"
    # the registered operator really ran in the fake mode: its fake maps [B, S, 3HD] x 2 streams to [B, S_out, H, D]
    # and the real kernel on real tensors equals the plain reference
    rot = tables(s_txt + s_img)
    g = torch.Generator().manual_seed(5)
    hidden, enc = torch.randn(b, s_img, 32, generator=g), torch.randn(b, s_txt, 32, generator=g)
    stock, fused, _ = attn_pair(7)
    fused.set_processor(qk.QKNormRopeAttnProcessor(public))
    want = stock(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)
    got = fused(hidden_states=hidden, encoder_hidden_states=enc, image_rotary_emb=rot)
    for a, w in zip(got, want):
        torch.testing.assert_close(a, w, rtol=1e-4, atol=1e-5)


def test_fullgraph_compile_with_the_custom_op_captures_one_graph_with_the_op(ref_turbo):
    public = make_custom_op()
    _, fused, _ = attn_pair(8)
    fused.set_processor(qk.QKNormRopeAttnProcessor(public))
    captured = []

    def backend(gm, example_inputs):
        captured.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(fused, backend=backend, fullgraph=True)
    g = torch.Generator().manual_seed(6)
    with torch.no_grad():
        compiled(hidden_states=torch.randn(2, 16, 32, generator=g), encoder_hidden_states=torch.randn(2, 6, 32, generator=g),
                 image_rotary_emb=tables(22))  # fmt: skip
    assert len(captured) == 1  # one graph, no break
    targets = [str(n.target) for n in captured[0].graph.nodes if n.op == "call_function"]
    assert any("dit_qk_norm_rope" in t for t in targets), targets
    assert not any(
        "rms_norm" in t or "stack" in t for t in targets
    )  # the unfused norm / rotation ops are gone
