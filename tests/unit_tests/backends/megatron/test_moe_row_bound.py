###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The row-bounded stage-2 permute / unpermute (``_triton/moe_row_bound.py``) against Turbo's own
``moe_permute`` / ``moe_unpermute``: bit-identical on the received rows, forward and backward, FP8 cast or
not, whatever the rows past them hold."""

from types import SimpleNamespace

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus_turbo.pytorch.core.backend import BackendType  # noqa: E402  isort:skip
import primus_turbo.pytorch as turbo  # noqa: E402  isort:skip

from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402  isort:skip
    PrimusTurboDeepEPTokenDispatcher,
)
from primus.backends.megatron.core.extensions._triton.moe_row_bound import (  # noqa: E402  isort:skip
    permute_preprocess_ahead,
    row_bounded_permute,
    row_bounded_unpermute,
)

H, TOPK, E_ALL, E_LOC, PAD = 384, 4, 32, 4, 16


def _bits(t):
    t = getattr(t, "_data", t)
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _map_entries(row_id_map, recv):
    # count, then the first `count` destinations and top-k positions; the other slots are scratch
    m = row_id_map[:recv].cpu()
    out = []
    for row in m.tolist():
        c = row[2 * E_LOC]
        out.append((c, row[:c], row[E_LOC : E_LOC + c]))
    return out


def _inputs(worst, recv, tail):
    g = torch.Generator(device="cuda").manual_seed(1)
    top = torch.rand(recv, E_ALL, device="cuda", generator=g).topk(TOPK, dim=1).indices
    local = torch.where(top < E_LOC, top, torch.full_like(top, -1))
    none = (local < 0).all(1)
    local[none, 0] = torch.randint(0, E_LOC, (int(none.sum()),), device="cuda", generator=g)
    idx = torch.full((worst, TOPK), -1, dtype=torch.int64, device="cuda")
    idx[:recv] = local
    probs = torch.zeros(worst, TOPK, device="cuda")
    probs[:recv] = torch.rand(recv, TOPK, device="cuda", generator=g) * (local >= 0)
    x = torch.randn(worst, H, dtype=torch.bfloat16, device="cuda", generator=g)
    gy = torch.randn(worst, H, dtype=torch.bfloat16, device="cuda", generator=g)
    x[recv:], gy[recv:] = tail, tail
    return idx, probs, x, gy


def _ahead(idx):
    # the count issued on a side stream, as token_dispatch does on the stream the dispatch ran on
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        return permute_preprocess_ahead(idx, num_local_experts=E_LOC, num_topk=TOPK, pad_multiple=PAD)


def _chain(bounded, idx, probs, x, gy, fp8, y_seed=2, ahead=False, fused_cast=False):
    q, gq = (torch.float8_e4m3fn, torch.float8_e5m2) if fp8 else (None, None)
    xi, pi = x.clone().requires_grad_(), probs.clone().requires_grad_()
    if bounded:
        permuted, rmap, tpe, bound, pprobs = row_bounded_permute(
            xi,
            idx,
            pi,
            num_local_experts=E_LOC,
            num_topk=TOPK,
            pad_multiple=PAD,
            num_permuted_tokens=-1,
            quantize_dtype=q,
            preprocessed=_ahead(idx) if ahead else None,
            fused_cast=fused_cast,
        )
    else:
        permuted, rmap, tpe, _, _, pprobs = turbo.ops.moe_permute(
            xi,
            topk_indices=idx,
            num_local_experts=E_LOC,
            num_topk=TOPK,
            pad_multiple=PAD,
            num_permuted_tokens=-1,
            probs=pi,
            probs_layout="topk",
            backend=BackendType.TURBO,
            quantize_dtype=q,
        )
    g = torch.Generator(device="cuda").manual_seed(y_seed)
    y = torch.randn(permuted.shape[0], H, dtype=torch.bfloat16, device="cuda", generator=g).requires_grad_()
    if bounded:
        out = row_bounded_unpermute(
            y,
            rmap,
            bound,
            restore_shape=x.shape,
            num_local_experts=E_LOC,
            num_topk=TOPK,
            pad_multiple=PAD,
            grad_quantize_dtype=gq,
            fused_cast=fused_cast,
        )
    else:
        out = turbo.ops.moe_unpermute(
            y,
            rmap,
            restore_shape=x.shape,
            num_local_experts=E_LOC,
            pad_multiple=PAD,
            backend=BackendType.TURBO,
            grad_quantize_dtype=gq,
        )[0]
    (gperm,) = torch.autograd.grad(out, y, gy)
    gp_in = torch.randn(permuted.shape[0], H, dtype=torch.bfloat16, device="cuda", generator=g)
    gpp = torch.randn(permuted.shape[0], device="cuda", generator=g)
    gx, gp = torch.autograd.grad([permuted, pprobs], [xi, pi], [gp_in, gpp])
    return dict(permuted=permuted, rmap=rmap, tpe=tpe, pprobs=pprobs, out=out, gperm=gperm, gx=gx, gp=gp)


@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("tail", [0.0, 1e4, float("nan")])
def test_bit_identical_on_received_rows(fp8, tail):
    worst, recv = 1024, 389
    idx, probs, x, gy = _inputs(worst, recv, 0.0)
    ref = _chain(False, idx, probs, x, gy, fp8)
    _, _, xt, gyt = _inputs(worst, recv, tail)
    new = _chain(True, idx, probs, xt, gyt, fp8)

    assert torch.equal(_bits(new["permuted"]), _bits(ref["permuted"]))
    assert torch.equal(_bits(new["gperm"]), _bits(ref["gperm"]))
    if fp8:
        assert torch.equal(new["permuted"]._scale_inv, ref["permuted"]._scale_inv)
        assert torch.equal(new["gperm"]._scale_inv, ref["gperm"]._scale_inv)
    assert torch.equal(new["tpe"], ref["tpe"])
    assert torch.equal(_bits(new["pprobs"]), _bits(ref["pprobs"]))
    assert _map_entries(new["rmap"], recv) == _map_entries(ref["rmap"], recv)
    for k in ("out", "gx", "gp"):
        assert torch.equal(_bits(new[k][:recv]), _bits(ref[k][:recv])), k
        assert torch.isfinite(new[k][:recv].float()).all(), k


def test_all_rows_received():
    worst = recv = 256
    idx, probs, x, gy = _inputs(worst, recv, 0.0)
    ref, new = _chain(False, idx, probs, x, gy, True), _chain(True, idx, probs, x, gy, True)
    assert torch.equal(_bits(new["permuted"]), _bits(ref["permuted"]))
    assert torch.equal(_bits(new["gx"]), _bits(ref["gx"]))


@pytest.mark.parametrize("fp8", [True, False])
def test_preprocessed_ahead_bit_identical(fp8):
    # the count from the side stream (no sync of the current stream) against the host-sync path's .item()
    worst, recv = 1024, 389
    idx, probs, x, gy = _inputs(worst, recv, 0.0)
    ref = _chain(True, idx, probs, x, gy, fp8)
    new = _chain(True, idx, probs, x, gy, fp8, ahead=True)
    for k in ("permuted", "gperm", "pprobs"):
        assert torch.equal(_bits(new[k]), _bits(ref[k])), k
    for k in ("out", "gx", "gp"):  # rows past the received ones are left unwritten
        assert torch.equal(_bits(new[k][:recv]), _bits(ref[k][:recv])), k
    if fp8:
        assert torch.equal(new["permuted"]._scale_inv, ref["permuted"]._scale_inv)
    assert torch.equal(new["tpe"], ref["tpe"])
    assert _map_entries(new["rmap"], recv) == _map_entries(ref["rmap"], recv)


@pytest.mark.parametrize("tail", [0.0, float("nan")])
@pytest.mark.parametrize("recv", [389, 1024])
def test_fused_permute_cast_bit_identical(recv, tail):
    # turbo_fused_permute_cast: the cast in the permute's load against the cast-then-permute chain
    worst = 1024
    idx, probs, x, gy = _inputs(worst, recv, tail)
    ref = _chain(True, idx, probs, x, gy, True)
    new = _chain(True, idx, probs, x, gy, True, fused_cast=True)
    for k in ("permuted", "gperm", "pprobs"):  # e4m3 forward, e5m2 combine-backward
        assert torch.equal(_bits(new[k]), _bits(ref[k])), k
    assert torch.equal(new["permuted"]._scale_inv, ref["permuted"]._scale_inv)
    assert torch.equal(new["gperm"]._scale_inv, ref["gperm"]._scale_inv)
    for k in ("out", "gx", "gp"):
        assert torch.equal(_bits(new[k][:recv]), _bits(ref[k][:recv])), k


# ---- turbo_fp8_delayed_scaling on the fused permute cast ----


def _delayed_chain(idx, probs, x, gy, sx, sg, cur):
    """The fused chain with delayed casts: scales sx (tokens) and sg (combine gradient), slots recorded."""
    slots = torch.zeros(2, 256, device="cuda")
    xi, pi = x.clone().requires_grad_(), probs.clone().requires_grad_()
    permuted, rmap, tpe, bound, pprobs = row_bounded_permute(
        xi,
        idx,
        pi,
        num_local_experts=E_LOC,
        num_topk=TOPK,
        pad_multiple=PAD,
        num_permuted_tokens=-1,
        quantize_dtype=torch.float8_e4m3fn,
        fused_cast=True,
        delayed=(sx, slots[0], cur),
    )
    g = torch.Generator(device="cuda").manual_seed(2)
    y = torch.randn(permuted.shape[0], H, dtype=torch.bfloat16, device="cuda", generator=g).requires_grad_()
    out = row_bounded_unpermute(
        y,
        rmap,
        bound,
        restore_shape=x.shape,
        num_local_experts=E_LOC,
        num_topk=TOPK,
        pad_multiple=PAD,
        grad_quantize_dtype=torch.float8_e5m2,
        fused_cast=True,
        delayed=(sg, slots[1], cur),
    )
    (gperm,) = torch.autograd.grad(out, y, gy)
    return permuted, gperm, slots.amax(-1)


@pytest.mark.parametrize("recv", [389, 1024])
def test_delayed_permute_cast_bitwise_at_current_scale(recv):
    worst = 1024
    idx, probs, x, gy = _inputs(worst, recv, 0.0)
    ref = _chain(True, idx, probs, x, gy, True, fused_cast=True)
    routed = torch.zeros(worst, dtype=torch.bool, device="cuda")
    routed[:recv] = (idx[:recv] >= 0).any(1)
    want = torch.stack([x[routed].abs().amax().float(), gy[routed].abs().amax().float()])
    # today's scales (fp8_max / routed amax, one float32 division), held: bit-identical data and scale_inv.
    # (``448.0 / want[0]`` would be ``want[0].reciprocal() * 448``: two roundings.)
    fp8_max = torch.tensor([448.0, 57344.0], device=want.device)
    sx, sg = (fp8_max / want).split(1)
    perm, gperm, amax = _delayed_chain(idx, probs, x, gy, sx, sg, False)
    assert torch.equal(_bits(perm), _bits(ref["permuted"])) and torch.equal(_bits(gperm), _bits(ref["gperm"]))
    assert torch.equal(perm._scale_inv.reshape(1), ref["permuted"]._scale_inv.reshape(1))
    assert torch.equal(gperm._scale_inv.reshape(1), ref["gperm"]._scale_inv.reshape(1))
    # the first step (no scale held): today's cast, its amax recorded
    perm0, gperm0, amax0 = _delayed_chain(
        idx, probs, x, gy, torch.ones(1, device="cuda"), torch.ones(1, device="cuda"), True
    )
    assert torch.equal(_bits(perm0), _bits(ref["permuted"])) and torch.equal(
        _bits(gperm0), _bits(ref["gperm"])
    )
    assert torch.equal(amax, want) and torch.equal(amax0, want)


@pytest.mark.parametrize(
    ("worst_case", "backend", "probs_dtype", "missing"),
    [
        (False, BackendType.TURBO, torch.float32, ["DeepEP's worst-case allocation mode"]),
        (True, None, torch.float32, ["Turbo's permute backend"]),
        (True, BackendType.TURBO, torch.bfloat16, ["float32 routing probabilities"]),
        (
            False,
            None,
            torch.bfloat16,
            [
                "DeepEP's worst-case allocation mode",
                "Turbo's permute backend",
                "float32 routing probabilities",
            ],
        ),
    ],
)
def test_row_bounded_names_its_missing_prerequisites(worst_case, backend, probs_dtype, missing):
    # turbo_sync_free_moe_row_bounded fails with what is missing, before any work, not with an assert
    dispatcher = SimpleNamespace(
        deepep_dispatcher=SimpleNamespace(
            tokens_per_expert=torch.empty(0 if worst_case else E_LOC, device="cuda"), permute_backend=backend
        )
    )
    hidden = torch.zeros(8, H, dtype=torch.bfloat16, device="cuda")
    probs = torch.zeros(8, TOPK, dtype=probs_dtype, device="cuda")
    with pytest.raises(ValueError, match="turbo_sync_free_moe_row_bounded requires") as err:
        PrimusTurboDeepEPTokenDispatcher._post_dispatch_row_bounded(dispatcher, hidden, probs, None)
    assert [m for m in missing if m in str(err.value)] == missing
    assert str(err.value).count(";") == len(missing) - 1
