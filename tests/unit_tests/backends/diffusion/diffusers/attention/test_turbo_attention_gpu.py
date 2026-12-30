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


def _rel_l2(a, b):
    """``|a - b| / |b|`` in fp32: how far the values are from the reference, not only whether they point the same way."""
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _norm_ratio(a, b):
    return (a.float().norm() / b.float().norm()).item()


# What the kernels give against fp32 SDPA on these shapes (MI355X, gfx950; the same numbers on every run), and the bounds
# set from it. Cosine is blind to a constant scale (``cos(c * a, a) = 1`` for any ``c > 0``): a lost FP8 descale or a
# softmax scale applied twice passes every cosine floor, so each tensor is also held to a relative L2 error and to a norm
# ratio near 1.
#   bf16 kernel: relative L2 0.0021 to 0.0037, norm ratio within 0.0006 of 1  -> bounds 0.01 and 0.005
#   FP8 kernel:  relative L2 0.053 to 0.065,  norm ratio 0.9967 to 0.9985      -> bounds 0.10 and 0.02
BF16_REL_L2, BF16_NORM_TOL = 0.01, 0.005
FP8_REL_L2, FP8_NORM_TOL = 0.10, 0.02


def _check(name, got, want, cos_floor, rel_l2, norm_tol):
    """``got`` against ``want``: the cosine floor, the relative L2 bound and the norm-ratio tolerance."""
    assert got.shape == want.shape, (name, got.shape, want.shape)
    assert _cos(got, want) >= cos_floor, (name, "cosine", _cos(got, want))
    assert _rel_l2(got, want) <= rel_l2, (name, "relative L2 error", _rel_l2(got, want))
    assert abs(_norm_ratio(got, want) - 1) <= norm_tol, (name, "norm ratio", _norm_ratio(got, want))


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
    _check("out", out, r_out, 0.9999, BF16_REL_L2, BF16_NORM_TOL)
    for name, got, want in zip("dq dk dv".split(), grads, r_grads):
        _check(name, got, want, 0.9999, BF16_REL_L2, BF16_NORM_TOL)


@pytest.mark.parametrize("sq", [256, 100], ids=["aligned", "queries_padded"])
def test_the_fp8_kernel_matches_torch_sdpa_to_fp8_rounding(sq):
    """Keys are aligned; with 100 queries the wrapper zero-pads them to 128 and cuts the output back. The floors are the
    FP8 rounding of q, k and v (about 0.998 here), well above what a wrong layout or padding would give; the relative L2
    error and the norm ratio catch a wrong scale, which the cosine cannot.
    """
    out, grads, (r_out, *r_grads) = _run(db._fp8_kernel(False), sq, 256, False)
    _check("out", out, r_out, 0.995, FP8_REL_L2, FP8_NORM_TOL)
    for name, got, want in zip("dq dk dv".split(), grads, r_grads):
        _check(name, got, want, 0.99, FP8_REL_L2, FP8_NORM_TOL)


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
        _check("out", out, _reference(q, k, v, g, False)[0], 0.9999, BF16_REL_L2, BF16_NORM_TOL)
    finally:
        db.uninstall_turbo_attention()
