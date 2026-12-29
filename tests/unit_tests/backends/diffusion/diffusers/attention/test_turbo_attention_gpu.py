###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Primus-Turbo attention kernels on a gfx950 GPU, against torch SDPA in fp32 (skipped anywhere else).

``test_turbo_wiring.py`` runs the override seam against fakes that compute exact SDPA, so it cannot tell a wrong kernel from a
right one. These tests run the real bf16 and FP8 kernels (forward and backward), the FP8 wrapper's query padding, and the
fallback of an FP8 call with unaligned keys to the bf16 kernel. Context parallelism (Ulysses, ring) needs several GPUs and is
not covered here.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)


def _gfx950_with_turbo():
    if not torch.cuda.is_available():
        return "no GPU"
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if "gfx950" not in arch:
        return f"not a gfx950 device ({arch or 'unknown'})"
    try:
        import primus_turbo.pytorch.ops  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        return f"Primus-Turbo does not import: {exc}"
    return None


pytestmark = pytest.mark.skipif(_gfx950_with_turbo() is not None, reason=_gfx950_with_turbo() or "")

HEADS, DIM = 4, 128


def _qkv(sq, sk, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    make = lambda s: torch.randn(
        1, s, HEADS, DIM, device="cuda", dtype=torch.bfloat16, generator=g
    )  # noqa: E731
    return make(sq), make(sk), make(sk), make(sq)  # q, k, v and the output gradient


def _reference(q, k, v, g, causal):
    """fp32 SDPA on the same values: ``(out, dq, dk, dv)`` in the ``[batch, seq, heads, dim]`` layout."""
    qf, kf, vf = (t.float().transpose(1, 2).requires_grad_() for t in (q, k, v))
    out = F.scaled_dot_product_attention(qf, kf, vf, is_causal=causal).transpose(1, 2)
    out.backward(g.float())
    return out.detach(), *(t.grad.transpose(1, 2) for t in (qf, kf, vf))


def _cos(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _run(kernel, sq, sk, causal):
    q, k, v, g = _qkv(sq, sk)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    out = kernel(q, k, v, causal=causal)
    out.backward(g)
    ref = _reference(q.detach(), k.detach(), v.detach(), g, causal)
    return out.detach(), (q.grad, k.grad, v.grad), ref


@pytest.mark.parametrize(
    "sq, sk, causal",
    [(256, 256, False), (256, 256, True), (100, 100, False), (1000, 32760, False)],
    ids=["aligned", "causal", "unaligned", "wan_480x832x81_self_keys"],
)
def test_the_bf16_kernel_matches_torch_sdpa(sq, sk, causal):
    out, grads, (r_out, *r_grads) = _run(db._flash_kernel(False), sq, sk, causal)
    assert out.shape == r_out.shape and _cos(out, r_out) >= 0.9999, _cos(out, r_out)
    for name, got, want in zip("dq dk dv".split(), grads, r_grads):
        assert _cos(got, want) >= 0.9999, (name, _cos(got, want))


@pytest.mark.parametrize("sq", [256, 100], ids=["aligned", "queries_padded"])
def test_the_fp8_kernel_matches_torch_sdpa_to_fp8_rounding(sq):
    """Keys are aligned; with 100 queries the wrapper zero-pads them to 128 and cuts the output back. The floors are the
    FP8 rounding of q, k and v (about 0.998 here), well above what a wrong scale, layout or padding would give.
    """
    out, grads, (r_out, *r_grads) = _run(db._fp8_kernel(False), sq, 256, False)
    assert out.shape == r_out.shape and _cos(out, r_out) >= 0.995, _cos(out, r_out)
    for name, got, want in zip("dq dk dv".split(), grads, r_grads):
        assert got.shape == want.shape and _cos(got, want) >= 0.99, (name, _cos(got, want))


def test_fp8_attention_with_unaligned_keys_runs_the_bf16_kernel(monkeypatch):
    """Through the installed override, on real tensors: 200 keys are not a multiple of 64, which the FP8 kernel cannot take,
    so the call must reach the bf16 Turbo kernel (recorded) and match SDPA to bf16 accuracy."""
    import primus_turbo.pytorch.ops as ops
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    bf16_kernel, ran = ops.flash_attn_func, []
    monkeypatch.setattr(ops, "flash_attn_func", lambda *a, **kw: ran.append(1) or bf16_kernel(*a, **kw))
    assert db.install_turbo_attention("fp8", configured_backend="flash")
    try:
        q, k, v, g = _qkv(256, 200)
        out = reg._backends[AttentionBackendName.FLASH](query=q, key=k, value=v)
        assert len(ran) == 1
        assert _cos(out, _reference(q, k, v, g, False)[0]) >= 0.9999
    finally:
        db.uninstall_turbo_attention()
