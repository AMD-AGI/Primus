###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Numerics of the FLUX blocks that call Primus-Turbo's fused FLUX ops, against diffusers' blocks.

WHAT THESE ARE DEFENDING:
  The patches re-implement diffusers' block forwards with Primus-Turbo's ops in the middle: the
  MLP's up-projection + GELU (``linear_gelu``, both block types), the q/k RMSNorm + RoPE of the
  attention processor (``dit_qk_norm_rope``, which adds the QKV biases), the single-stream adaLN
  (``adaln_modulate``) and the dual-stream gated residual + second adaLN (``gated_residual_adaln``).
  A wrong chunk, slice, bias or residual in that wiring still produces plausible numbers, so the outputs and every input
  and parameter gradient of a patched block are compared with diffusers' block in FP32, and must be
  as close to it as diffusers' block in BF16 is (twice its distance, plus a small floor). Calls an
  op does not take (token counts off its tiling) must take the fallback path and still match. The
  fallbacks match the references too, so each test also counts the calls of every op: a guard that
  always declined would otherwise pass. An adaLN norm the op cannot compute (a LayerNorm with weights)
  must take the fallback too.

  A QKV projection that a low-precision swap replaced runs its own forward, its bias included, so the
  q/k op must not add that bias again.

  Training hands the blocks FP32 rotary tables. The q/k op must take them as they are, and in BF16 with
  ``flux_qk_rope_bf16_tables``, the one table dtype for which Primus-Turbo runs the op's FlyDSL backward.

The ops are specialized to the training's layout (hidden size 3072, head dim 128, token counts in
multiples of 256), so the tests run one block of it on a small batch. They need a GPU, Primus-Turbo
with the ops above and the diffusers forwards the patches re-implement, and skip elsewhere. The ops
run on every GPU (FlyDSL kernels on gfx950, Triton and eager PyTorch elsewhere); the adaLN patches
decline off gfx950 only because the ops are no faster there, so the tests lift that gate and check
the wiring on any GPU. The class-level patches are undone after each test.
"""

import copy

import pytest

torch = pytest.importorskip("torch")
transformer_flux = pytest.importorskip("diffusers.models.transformers.transformer_flux")

_OPS = ("adaln_modulate", "gated_residual_adaln", "linear_gelu", "dit_qk_norm_rope")


def _turbo_flux_ops() -> bool:
    # Importing Primus-Turbo needs a GPU, so only after torch.cuda.is_available().
    try:
        import primus_turbo.pytorch.ops as ops
    except ImportError:
        return False
    return all(hasattr(ops, name) for name in _OPS)


def _known_diffusers() -> bool:
    from diffusers.models.activations import GELU
    from diffusers.models.attention import FeedForward
    from diffusers.models.normalization import AdaLayerNormZeroSingle

    from primus.backends.automodel.models.flux import (
        adaln,
        adaln_dual,
        mlp_gelu,
        pinned_source,
    )

    return all(
        pinned_source.digest(fn) == expected
        for fn, expected in (
            (transformer_flux.FluxSingleTransformerBlock.forward, mlp_gelu.SINGLE_FORWARD_DIGEST),
            (FeedForward.forward, mlp_gelu.FEED_FORWARD_DIGEST),
            (GELU.forward, mlp_gelu.GELU_FORWARD_DIGEST),
            (AdaLayerNormZeroSingle.forward, adaln.ADA_NORM_FORWARD_DIGEST),
            (transformer_flux.FluxTransformerBlock.forward, adaln_dual.DUAL_FORWARD_DIGEST),
        )
    )


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the ops run on a GPU"),
    pytest.mark.skipif(
        not (torch.cuda.is_available() and _turbo_flux_ops()),
        reason="needs Primus-Turbo's adaln_modulate, gated_residual_adaln, linear_gelu and dit_qk_norm_rope",
    ),
    pytest.mark.skipif(
        not _known_diffusers(), reason="the patches re-implement diffusers 0.38.0's to 0.43.0's forwards"
    ),
]

BF16, DEV = torch.bfloat16, "cuda"
B, S_IMG, C, H, D = 2, 256, 3072, 24, 128


def _rel(a, ref):
    a, ref = a.double(), ref.double()
    return ((a - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def _check(name, got, ref32, ref16):
    err, err16 = _rel(got, ref32), _rel(ref16, ref32)
    assert err <= 2 * err16 + 2e-3, f"{name}: {err:.2e} from FP32, the BF16 reference {err16:.2e}"


def _randn(*shape, scale=1.0, gen):
    return (torch.randn(*shape, generator=gen, device=DEV) * scale).to(BF16)


@pytest.fixture
def gen():
    return torch.Generator(device=DEV).manual_seed(0)


@pytest.fixture
def patches(flux_fused_patches, monkeypatch):
    """The patch modules, with the adaLN patches' gfx950-only gate lifted."""
    from primus.backends.automodel.models.flux.turbo_ops import turbo_ops

    def on_any_gpu(tag, *names, gain_on_gfx950_only=False):
        return turbo_ops(tag, *names)

    monkeypatch.setattr(flux_fused_patches.adaln, "turbo_ops", on_any_gpu)
    monkeypatch.setattr(flux_fused_patches.adaln_dual, "turbo_ops", on_any_gpu)
    return flux_fused_patches


@pytest.fixture
def calls(monkeypatch):
    """How often each op ran. Set before the installs, which may keep a reference to an op."""
    import primus_turbo.pytorch.ops as ops

    counts = dict.fromkeys(_OPS, 0)
    for name in _OPS:

        def counted(*args, _name=name, _real=getattr(ops, name), **kwargs):
            counts[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(ops, name, counted)
    return counts


def _tables(s_txt, dtype=BF16):
    ids = torch.zeros(s_txt + S_IMG, 3)
    side = int(S_IMG**0.5)
    ids[s_txt:, 1] = torch.arange(S_IMG) // side
    ids[s_txt:, 2] = torch.arange(S_IMG) % side
    cos, sin = transformer_flux.FluxPosEmbed(theta=10000, axes_dim=[16, 56, 56])(ids.to(DEV))
    # FluxPosEmbed builds FP32 tables, and AutoModel's FSDP2 policy leaves the block inputs uncast, so
    # training hands the blocks FP32 tables (test_fp32_rotary_tables). The other tests round them to BF16.
    return cos.to(dtype), sin.to(dtype)


def _block(cls):
    """A block of the training's shape with fused QKV projections and BF16-representable FP32 weights."""
    torch.manual_seed(0)
    block = cls(dim=C, num_attention_heads=H, attention_head_dim=D).to(DEV)
    block.attn.fuse_projections()
    with torch.no_grad():
        for name, p in block.named_parameters():
            if name.split(".")[-2].startswith("norm_"):
                p.normal_(1.0, 0.1)
    return block.to(BF16).float()


class SwappedLinear(torch.nn.Linear):
    """What a low-precision swap puts in place of a linear: a subclass with its own forward."""


def _swap_qkv(block):
    """``block`` with its fused QKV projections replaced by ``SwappedLinear`` modules of the same weights."""
    for name in ("to_qkv", "to_added_qkv"):
        linear = getattr(block.attn, name, None)
        if linear is None:
            continue
        swapped = SwappedLinear(
            linear.in_features, linear.out_features, device=linear.weight.device, dtype=linear.weight.dtype
        )
        swapped.load_state_dict(linear.state_dict())
        setattr(block.attn, name, swapped)
    return block


def _installed_processor(block):
    """``block`` with the processor its attention is now built with. The blocks are built before the
    installs, so that the references run diffusers' processor."""
    block.attn.set_processor(transformer_flux.FluxAttention._default_processor_cls())
    return block


def _inputs(s_txt, gen):
    inputs = (_randn(B, S_IMG, C, gen=gen), _randn(B, s_txt, C, gen=gen), _randn(B, C, gen=gen))
    upstream = (_randn(B, s_txt, C, gen=gen), _randn(B, S_IMG, C, gen=gen))
    return inputs, upstream, _tables(s_txt)


def _run(block, dtype, inputs, upstream, rope, rope_dtype=None):
    """Outputs, input gradients and parameter gradients of a copy of ``block`` run in ``dtype``, with the
    rotary tables in ``rope_dtype`` (default ``dtype``)."""
    block = copy.deepcopy(block).to(dtype)
    leaves = [t.detach().to(dtype).requires_grad_() for t in inputs]
    outs = block(*leaves, image_rotary_emb=tuple(t.to(rope_dtype or dtype) for t in rope))
    torch.autograd.backward(outs, [u.to(o.dtype) for u, o in zip(upstream, outs)])
    grads = {n: p.grad for n, p in block.named_parameters() if p.grad is not None}
    return [o.detach() for o in outs], [t.grad for t in leaves], grads


def _compare(got, ref32, ref16):
    for i, (g, r, b) in enumerate(zip(got[0], ref32[0], ref16[0])):
        _check(f"output {i}", g, r, b)
    for name, g, r, b in zip(("hidden_states", "encoder_hidden_states", "temb"), got[1], ref32[1], ref16[1]):
        _check(f"{name}.grad", g, r, b)
    assert got[2].keys() == ref32[2].keys()
    for name, g in got[2].items():
        _check(f"{name}.grad", g, ref32[2][name], ref16[2][name])


@pytest.mark.parametrize("s_txt,takes_adaln", [(256, True), (64, False)])
def test_single_stream_block(s_txt, takes_adaln, patches, calls, gen):
    """GELU + concat, q/k norm + RoPE and adaLN fused; 64 text tokens leave the adaLN's tiling and keep
    the fused GELU forward around the other two ops."""
    block = _block(transformer_flux.FluxSingleTransformerBlock)
    args = _inputs(s_txt, gen)
    ref32, ref16 = _run(block, torch.float32, *args), _run(block, BF16, *args)
    assert patches.mlp_gelu.install() and patches.qk_norm_rope.install() and patches.adaln.install()
    _compare(_run(_installed_processor(block), BF16, *args), ref32, ref16)
    assert calls == {
        "adaln_modulate": int(takes_adaln),
        "gated_residual_adaln": 0,
        "linear_gelu": 1,
        "dit_qk_norm_rope": 1,
    }


def test_single_stream_block_with_an_affine_ada_norm(patches, calls, gen):
    """The adaLN forward computes only an affine-free LayerNorm from its eps; one with weights keeps the
    fused GELU forward around the other two ops."""
    block = _block(transformer_flux.FluxSingleTransformerBlock)
    block.norm.norm = torch.nn.LayerNorm(C, eps=1e-6, device=DEV)
    with torch.no_grad():
        block.norm.norm.weight.normal_(1.0, 0.1)
        block.norm.norm.bias.normal_(0.0, 0.1)
    block = block.to(BF16).float()
    args = _inputs(256, gen)
    ref32, ref16 = _run(block, torch.float32, *args), _run(block, BF16, *args)
    assert patches.mlp_gelu.install() and patches.qk_norm_rope.install() and patches.adaln.install()
    _compare(_run(_installed_processor(block), BF16, *args), ref32, ref16)
    assert calls == {
        "adaln_modulate": 0,
        "gated_residual_adaln": 0,
        "linear_gelu": 1,
        "dit_qk_norm_rope": 1,
    }


@pytest.mark.parametrize("s_txt,takes_op", [(256, True), (128, True), (48, False)])
def test_dual_stream_block(s_txt, takes_op, patches, calls, gen):
    """GELU, q/k norm + RoPE and the gated residual + second adaLN fused. The two streams may differ
    in length (the op takes any multiples of 32); 48 text tokens leave its tiling and keep diffusers'
    forward around the other two ops."""
    block = _block(transformer_flux.FluxTransformerBlock)
    args = _inputs(s_txt, gen)
    ref32, ref16 = _run(block, torch.float32, *args), _run(block, BF16, *args)
    assert patches.mlp_gelu.install() and patches.qk_norm_rope.install() and patches.adaln_dual.install()
    _compare(_run(_installed_processor(block), BF16, *args), ref32, ref16)
    assert calls == {
        "adaln_modulate": 0,
        "gated_residual_adaln": int(takes_op),
        "linear_gelu": 2,
        "dit_qk_norm_rope": 1,
    }


@pytest.mark.parametrize("block_cls", ["FluxSingleTransformerBlock", "FluxTransformerBlock"])
def test_swapped_qkv_projections(block_cls, patches, calls, gen):
    """QKV projections a low-precision swap replaced: the q/k op still runs, without adding their biases."""
    block = _swap_qkv(_block(getattr(transformer_flux, block_cls)))
    args = _inputs(256, gen)
    ref32, ref16 = _run(block, torch.float32, *args), _run(block, BF16, *args)
    assert patches.qk_norm_rope.install()
    _compare(_run(_installed_processor(block), BF16, *args), ref32, ref16)
    assert calls["dit_qk_norm_rope"] == 1


@pytest.fixture
def op_tables(calls, monkeypatch):
    """The dtype of the cos table each call of ``dit_qk_norm_rope`` got. Set before the installs."""
    import primus_turbo.pytorch.ops as ops

    seen = {"cos": []}

    def recorded(*args, _real=ops.dit_qk_norm_rope, **kwargs):
        seen["cos"].append(args[3].dtype)
        return _real(*args, **kwargs)

    monkeypatch.setattr(ops, "dit_qk_norm_rope", recorded)
    return seen


@pytest.mark.parametrize("bf16_tables", [False, True])
@pytest.mark.parametrize("block_cls", ["FluxSingleTransformerBlock", "FluxTransformerBlock"])
def test_fp32_rotary_tables(block_cls, bf16_tables, patches, calls, op_tables, set_option, gen):
    """FP32 tables, as training's blocks get them: the op takes them as they are, or in BF16 with
    ``flux_qk_rope_bf16_tables``, which lets its FlyDSL backward run on gfx950. The block matches diffusers'
    either way. The test checks that Primus hands the op BF16 tables; which backward Primus-Turbo then runs
    is its own choice and is checked by timing, not here."""
    block = _block(getattr(transformer_flux, block_cls))
    inputs, upstream, _ = _inputs(256, gen)
    rope = _tables(256, torch.float32)
    ref32 = _run(block, torch.float32, inputs, upstream, rope)
    ref16 = _run(block, BF16, inputs, upstream, rope)
    set_option("primus_perf.flux_qk_rope_bf16_tables", bf16_tables)
    assert patches.qk_norm_rope.install()
    got = _run(_installed_processor(block), BF16, inputs, upstream, rope, rope_dtype=torch.float32)
    _compare(got, ref32, ref16)
    assert calls["dit_qk_norm_rope"] == 1
    assert op_tables["cos"] == [BF16 if bf16_tables else torch.float32]


def test_the_processors_log_call_is_a_compiled_blocks_only_graph_break(patches, monkeypatch, gen):
    """The processor's log call runs outside the compiled graph, so the first call of a compiled block
    breaks the graph there in every frame that is being traced: the block's forward, the attention
    module's forward and the processor's ``__call__``. Dynamo guards on the set of reasons already
    logged, so the next call recompiles the processor's frame without the log call. The frames above it
    keep the break they compiled on the first call, so the block keeps running as several graphs.

    Dynamo counts graph breaks only while it traces, so the test also counts compiled graphs. Run 1 must
    break at the log call. Run 2 must compile again, which shows that the changed ``_seen`` made the
    processor retrace, and that trace must have no break. Run 3 must neither compile nor break. A fresh
    trace with the reason already logged must then give one graph and no break, which shows that the log
    call is the block's only break."""
    import torch._dynamo.testing
    from torch._dynamo.utils import counters

    from primus.backends.automodel.models.flux import attn_processor

    monkeypatch.setattr(attn_processor, "_seen", set())
    assert patches.qk_norm_rope.install()
    block = _installed_processor(_block(transformer_flux.FluxSingleTransformerBlock)).to(BF16)
    inputs, _, rope = _inputs(256, gen)
    torch._dynamo.reset()
    try:
        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        compiled = torch.compile(block, backend=cnt)

        def run():
            with torch.no_grad():
                compiled(*inputs, image_rotary_emb=rope)

        counters.clear()
        run()
        assert "fused" in attn_processor._seen
        assert sum(counters["graph_break"].values()) >= 1
        n1 = cnt.frame_count
        assert n1 >= 1
        counters.clear()
        run()
        n2 = cnt.frame_count
        assert n2 > n1
        assert dict(counters["graph_break"]) == {}
        run()
        assert cnt.frame_count == n2
        assert dict(counters["graph_break"]) == {}
        with torch.no_grad():
            explanation = torch._dynamo.explain(block)(*inputs, image_rotary_emb=rope)
        assert explanation.graph_break_count == 0, explanation.break_reasons
        assert explanation.graph_count == 1
    finally:
        torch._dynamo.reset()
        counters.clear()


# --- MX QKV projections with the bias in the q/k op (primus_perf.flux_qkv_bias_in_op) ----------------------
#
# MX linears cannot be compared with an FP32 block, since their GEMMs are quantized. The fused block is
# compared with the unfused block of the same MX linears, whose GEMMs are identical, with the biases made
# large so that a bias that is dropped or added twice shows. The tests run once per forward format in
# MX_FORWARDS: an entry names the probe that says whether the installed Primus-Turbo and GPU support it,
# the GEMM backend string and the settings it needs. The test counts the layer's calls of ``gemm_fp8``.


def _mxfp8_gpu() -> bool:
    """MXFP8 and MXFP4 run on gfx950 and newer, and the layer needs Primus-Turbo's ``gemm_fp8``."""
    if not torch.cuda.is_available():
        return False
    try:
        import primus_turbo.pytorch.ops  # noqa: F401

        from primus.backends.automodel.quantization import _mx_common

        _mx_common.require_turbo()
        return torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx95")
    except Exception:  # noqa: BLE001  (RuntimeError: Primus-Turbo without #800 and #826)
        return False


MX_FORWARDS = {
    "mxfp8": {
        "supported": _mxfp8_gpu,
        "reason": "needs a gfx950 GPU and a Primus-Turbo with gemm_fp8 and its MXFP4 backward configuration",
        "backend": "fp8:flydsl,fp4:flydsl",
        "options": {},
    },
}

MX_OUT_TOL, MX_GRAD_TOL = 2e-2, 5e-2


@pytest.fixture
def mx_env(request, set_option):
    """The MX linear recipe of the forward format ``request.param``. The fixture pins the library, so that
    each block test does not depend on the layer's default; test_mx_linear.py's
    test_the_record_shows_flydsl_serving_every_gemm covers the default path. Yields the format's MX_FORWARDS
    entry; skips where the format is not supported."""
    import os

    entry = MX_FORWARDS[request.param]
    if not (torch.cuda.is_available() and entry["supported"]()):
        pytest.skip(entry["reason"])

    import primus_turbo.common.envs as envs
    from primus_turbo.pytorch.core.backend import GlobalBackendManager

    set_option("primus_turbo.mx_forward", request.param)
    for key, value in entry["options"].items():
        set_option(f"primus_turbo.{key}", value)
    names = ("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE", "PRIMUS_TURBO_STRICT_DISPATCH")
    saved = {n: os.environ.get(n) for n in names}
    for n, v in zip(names, (entry["backend"], "0", "1")):
        envs.set_env(n, v)
    GlobalBackendManager.reset()
    yield entry
    for n, v in saved.items():
        envs.set_env(n, v)
    GlobalBackendManager.reset()


requires_mx_forward = pytest.mark.parametrize("mx_env", list(MX_FORWARDS), indirect=True)


def _mx_qkv_block(cls):
    """``_block(cls)`` in BF16 with the QKV projections replaced by ``MXLinear`` modules of the same
    weights, and large biases on them. Returns the block and the number of projections swapped."""
    from primus.backends.automodel.quantization.mx_linear import MXLinear

    block = _block(cls).to(BF16)
    swapped = 0
    for name in ("to_qkv", "to_added_qkv"):
        linear = getattr(block.attn, name, None)
        if linear is None:
            continue
        mx = MXLinear(linear.in_features, linear.out_features, bias=True, device=DEV, dtype=BF16)
        mx.load_state_dict(linear.state_dict())
        with torch.no_grad():
            mx.bias.normal_(0.0, 0.5)
        setattr(block.attn, name, mx)
        swapped += 1
    return block, swapped


def _compare_mx(got, ref):
    for i, (g, r) in enumerate(zip(got[0], ref[0])):
        assert _rel(g, r) <= MX_OUT_TOL, f"output {i}: {_rel(g, r):.2e}"
    for name, g, r in zip(("hidden_states", "encoder_hidden_states", "temb"), got[1], ref[1]):
        assert _rel(g, r) <= MX_GRAD_TOL, f"{name}.grad: {_rel(g, r):.2e}"
    assert got[2].keys() == ref[2].keys()
    for name, g in got[2].items():
        assert _rel(g, ref[2][name]) <= MX_GRAD_TOL, f"{name}.grad: {_rel(g, ref[2][name]):.2e}"


@requires_mx_forward
def test_mx_linear_forward_no_bias_plus_the_bias_is_forward(mx_env, gen):
    """The GEMM without its bias add, plus the bias, is the layer's forward: what the q/k op takes over."""
    from primus.backends.automodel.quantization.mx_linear import MXLinear

    mx = MXLinear(C, 3 * C, bias=True, device=DEV, dtype=BF16)
    with torch.no_grad():
        mx.bias.normal_(0.0, 0.5)
    x = _randn(B, 256, C, gen=gen)
    with torch.no_grad():
        assert torch.equal(mx.forward_no_bias(x) + mx.bias, mx(x))


@requires_mx_forward
@pytest.mark.parametrize("bias_in_op", [False, True])
@pytest.mark.parametrize("block_cls", ["FluxSingleTransformerBlock", "FluxTransformerBlock"])
def test_mx_qkv_projections_with_the_bias_in_the_op(
    block_cls, bias_in_op, patches, calls, mx_env, set_option, monkeypatch, gen
):
    """MX QKV projections with ``flux_qkv_bias_in_op`` off (each runs its own forward, bias included) and on
    (the GEMMs run without the bias and the q/k op adds it and returns its gradient): outputs, input
    gradients and every parameter gradient, the bias gradients among them, match the unfused block of the
    same MX linears."""
    import primus_turbo.pytorch.ops as turbo_ops

    from primus.backends.automodel.models.flux.attn_processor import (
        PrimusFluxAttnProcessor,
    )
    from primus.backends.automodel.quantization.mx_linear import MXLinear

    block, swapped = _mx_qkv_block(getattr(transformer_flux, block_cls))
    args = _inputs(256, gen)
    ref = _run(block, BF16, *args)

    seen = {"gemm_fp8": 0, "no_bias": 0}

    def counted_gemm(*a, _real=turbo_ops.gemm_fp8, **k):
        seen["gemm_fp8"] += 1
        return _real(*a, **k)

    def counted_no_bias(self, x, _real=MXLinear.forward_no_bias):
        seen["no_bias"] += 1
        return _real(self, x)

    monkeypatch.setattr(turbo_ops, "gemm_fp8", counted_gemm)
    monkeypatch.setattr(MXLinear, "forward_no_bias", counted_no_bias)
    # install() sets the class attribute from the key; restore it afterwards.
    monkeypatch.setattr(PrimusFluxAttnProcessor, "qkv_bias_in_op", PrimusFluxAttnProcessor.qkv_bias_in_op)
    set_option("primus_perf.flux_qkv_bias_in_op", bias_in_op)
    assert patches.qk_norm_rope.install()
    assert PrimusFluxAttnProcessor.qkv_bias_in_op is bias_in_op
    _compare_mx(_run(_installed_processor(block), BF16, *args), ref)
    assert calls["dit_qk_norm_rope"] == 1
    # One GEMM per projection either way; the bias-free forward runs only with the key on.
    assert seen["gemm_fp8"] == swapped
    assert seen["no_bias"] == (swapped if bias_in_op else 0)
