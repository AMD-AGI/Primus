###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
"""``expert_backend: grouped_mm``: token-choice experts through Primus-Turbo's ``grouped_gemm``.

CPU only. Turbo is replaced by a reference that follows its documented contract (``fake_turbo_grouped_gemm``: slices by ``group_offs``);
the equivalence is against the ``loop`` backend and the naive per-token reference. GPU numerics and speed of the real op are not covered here (the guide lists the GPU smoke of the EP trainer with the real op).
"""

import sys

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice_worker as worker,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_ep_token_choice import (  # noqa: E402,F401
    _load,
    _moe,
)


@pytest.fixture
def fake_turbo(monkeypatch):
    monkeypatch.setattr(tc, "turbo_grouped_gemm", worker.fake_turbo_grouped_gemm)


def _run(moe, x, g):
    y, _ = moe(x)
    (y * g).sum().backward()
    return y.detach(), {n: p.grad.clone() for n, p in moe.named_parameters()}, x.grad.clone()


def _compare_to_loop(kw=None, tokens=24):
    """grouped_mm vs loop on identical weights: forward, every parameter gradient, input gradient."""
    a, b = _moe(**(kw or {})), _moe(**(kw or {}))
    b.load_state_dict(a.state_dict())
    a.experts.backend, b.experts.backend = "loop", "grouped_mm"
    x = torch.randn(tokens, 16)
    g = torch.randn(tokens, 16)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    ya, ga, xga = _run(a, xa, g)
    yb, gb, xgb = _run(b, xb, g)
    worker._close(yb, ya, "forward")
    worker._close(xgb, xga, "input gradient")
    for n in ga:
        worker._close(gb[n], ga[n], f"gradient {n}")


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(norm_topk_prob=True, route_scale=2.0),
        dict(score_func="sigmoid", norm_topk_prob=True),
        dict(top_k=1),
        dict(top_k=8),
    ],
)
def test_grouped_mm_equals_the_loop_backend(fake_turbo, kw):
    _compare_to_loop(kw)


def test_grouped_mm_equals_the_naive_per_token_reference(fake_turbo):
    moe = _moe()
    moe.experts.backend = "grouped_mm"
    x = torch.randn(24, 16)
    y, _ = moe(x)
    want, _, _ = worker._naive_moe(moe, x, moe.gate.e_score_correction_bias)
    worker._close(y, want, "forward")


def test_an_empty_expert_still_gets_a_gradient_tensor_from_the_reference(fake_turbo):
    """With few tokens some experts get no rows: the zero-length group must not break the call (Turbo's own zero-grad behaviour is not covered here)."""
    moe = _moe(top_k=1)
    moe.experts.backend = "grouped_mm"
    x = torch.randn(3, 16)
    y, _ = moe(x)
    y.sum().backward()
    assert moe.experts.gate_up_proj.grad is not None


def test_the_op_is_called_with_int64_lens_offsets_and_the_documented_layout(fake_turbo, monkeypatch):
    seen = []
    inner = worker.fake_turbo_grouped_gemm()

    def spy(a, b, lens, offs):
        seen.append((a.shape, b.shape, lens.tolist(), offs.tolist()))
        return inner(a, b, lens, offs)

    monkeypatch.setattr(tc, "turbo_grouped_gemm", lambda: spy)
    moe = _moe()
    moe.experts.backend = "grouped_mm"
    moe(torch.randn(10, 16))
    assert len(seen) == 2  # up and down
    (a1, b1, lens, offs), (a2, b2, _, _) = seen
    assert b1 == (8, 16, 24) and b2 == (8, 12, 16) and a1 == (20, 16) and a2 == (20, 12)
    assert sum(lens) == 20 and offs[0] == 0 and offs[-1] == 20


# ---------------------------------------------------------------- mutants: each broken variant must fail the equivalence


def _mut_offsets_without_zero(x, counts, w_up, w_down, lens=None):
    gg = tc.turbo_grouped_gemm()
    offs = torch.cumsum(lens, 0)
    offs = torch.cat([offs, offs[-1:]])  # wrong: inclusive prefix sum, no leading zero
    gate, up = gg(x, w_up, lens, offs).chunk(2, dim=-1)
    return gg(F.silu(gate) * up, w_down, lens, offs)


def _mut_lens_order_reversed(x, counts, w_up, w_down, lens=None):
    gg = tc.turbo_grouped_gemm()
    lens = lens.flip(0)  # wrong group order: rows belong to other experts
    offs = torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)])
    gate, up = gg(x, w_up, lens, offs).chunk(2, dim=-1)
    return gg(F.silu(gate) * up, w_down, lens, offs)


def _mut_ungated(x, counts, w_up, w_down, lens=None):
    gg = tc.turbo_grouped_gemm()
    lens = lens if counts is None else torch.tensor(counts, dtype=torch.int64)
    offs = torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)])
    _, up = gg(x, w_up, lens, offs).chunk(2, dim=-1)
    return gg(up, w_down, lens, offs)  # wrong: no silu(gate) factor


def _mut_gate_up_swapped(x, counts, w_up, w_down, lens=None):
    gg = tc.turbo_grouped_gemm()
    lens = lens if counts is None else torch.tensor(counts, dtype=torch.int64)
    offs = torch.cat([lens.new_zeros(1), torch.cumsum(lens, 0)])
    up, gate = gg(x, w_up, lens, offs).chunk(2, dim=-1)  # wrong: halves swapped
    return gg(F.silu(gate) * up, w_down, lens, offs)


def _mut_unsorted_rows(x, counts, w_up, w_down, lens=None):
    return (
        tc.experts_grouped_mm(x.flip(0), counts, w_up, w_down, lens).flip(0).roll(1, 0)
    )  # wrong token ordering


@pytest.mark.parametrize(
    "mutant",
    [
        _mut_offsets_without_zero,
        _mut_lens_order_reversed,
        _mut_ungated,
        _mut_gate_up_swapped,
        _mut_unsorted_rows,
    ],
)
def test_mutants_are_killed(fake_turbo, monkeypatch, mutant):
    _compare_to_loop()  # the unbroken backend passes
    monkeypatch.setitem(tc.EXPERT_COMPUTE, "grouped_mm", mutant)
    with pytest.raises(AssertionError):
        _compare_to_loop()


# ---------------------------------------------------------------- refusals


def _no_turbo(monkeypatch):
    monkeypatch.setitem(sys.modules, "primus_turbo", None)  # import raises ImportError
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch", None)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", None)


def test_grouped_mm_without_turbo_is_refused_at_construction(monkeypatch):
    _no_turbo(monkeypatch)
    with pytest.raises(ValueError, match="needs Primus-Turbo's grouped_gemm"):
        tc.TokenChoiceExperts(8, 16, 12, backend="grouped_mm")


def test_grouped_mm_without_turbo_is_refused_at_setup(fresh_options, monkeypatch):
    _no_turbo(monkeypatch)
    _load(primus_diffusion_moe={"router": "token_choice", "expert_backend": "grouped_mm"})
    with pytest.raises(ValueError, match="needs Primus-Turbo's grouped_gemm"):
        ep.validate_expert_backend()


def test_the_setup_check_is_silent_for_the_default_and_for_loop(fresh_options, monkeypatch):
    _no_turbo(monkeypatch)
    _load()
    ep.validate_expert_backend()
    _load(primus_diffusion_moe={"router": "token_choice", "expert_backend": "loop"})
    ep.validate_expert_backend()


def test_the_setup_check_passes_when_turbo_is_present(fresh_options, fake_turbo):
    _load(primus_diffusion_moe={"router": "token_choice", "expert_backend": "grouped_mm"})
    ep.validate_expert_backend()
    assert ep.EpConfig.from_options().expert_backend == "grouped_mm"


def test_grouped_mm_is_refused_with_expert_choice(fresh_options):
    _load(primus_diffusion_moe={"expert_backend": "grouped_mm"})
    with pytest.raises(ValueError, match="need primus_diffusion_moe.router: token_choice"):
        ep.EpConfig.from_options()


def _fake_real_ops(monkeypatch, calls):
    import types

    def grouped_gemm(a, b, group_lens, group_offs=None, trans_b=False, **kw):
        calls.append((a.dtype, b.dtype))
        return a @ b[0]

    fake_ops = types.ModuleType("primus_turbo.pytorch.ops")
    fake_ops.grouped_gemm = grouped_gemm
    for name in ("primus_turbo", "primus_turbo.pytorch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", fake_ops)
    return tc.turbo_grouped_gemm()


def test_the_real_wrapper_casts_fp32_to_the_autocast_dtype_like_a_matmul(monkeypatch):
    calls = []
    run = _fake_real_ops(monkeypatch, calls)
    args = (torch.zeros(2, 4), torch.zeros(1, 4, 4), torch.tensor([2]), torch.tensor([0, 2]))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        run(*args)
    assert calls == [
        (torch.bfloat16, torch.bfloat16)
    ]  # fp32 activations and fp32 master weights both follow autocast
    calls.clear()
    with torch.autocast("cpu", dtype=torch.float16):
        run(*args)
    assert calls == [(torch.float16, torch.float16)]


def test_the_real_wrapper_still_refuses_fp32_when_autocast_is_off(monkeypatch):
    run = _fake_real_ops(monkeypatch, [])
    with pytest.raises(ValueError, match="autocast off"):
        run(torch.zeros(2, 4), torch.zeros(1, 4, 4), torch.tensor([2]), torch.tensor([0, 2]))


def test_mutant_a_wrapper_without_the_autocast_cast_fails_the_autocast_call(monkeypatch):
    run = _fake_real_ops(monkeypatch, [])
    monkeypatch.setattr(tc, "autocast_dtype", lambda device: None)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="autocast off"):
            run(torch.zeros(2, 4), torch.zeros(1, 4, 4), torch.tensor([2]), torch.tensor([0, 2]))


def test_an_fp32_model_under_autocast_runs_grouped_mm_and_matches_the_fp32_loop(fake_turbo):
    a, b = _moe(), _moe()
    b.load_state_dict(a.state_dict())
    a.experts.backend, b.experts.backend = "loop", "grouped_mm"
    x = torch.randn(24, 16)
    want, _ = a(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, _ = b(x)
    assert got.dtype == torch.float32  # the combine is back in the input dtype
    torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)


def test_grouped_mm_at_ep1_needs_no_host_counts_and_uses_the_device_counts(monkeypatch):
    seen = []
    inner = worker.fake_turbo_grouped_gemm()

    def spy(a, b, lens, offs):
        seen.append((lens.device.type, lens.dtype))
        return inner(a, b, lens, offs)

    monkeypatch.setattr(tc, "turbo_grouped_gemm", lambda: spy)
    host = []
    orig = tc.EXPERT_COMPUTE["grouped_mm"]
    monkeypatch.setitem(
        tc.EXPERT_COMPUTE,
        "grouped_mm",
        lambda x, counts, wu, wd, lens=None: (host.append(counts), orig(x, counts, wu, wd, lens))[1],
    )
    moe = _moe()
    moe.experts.backend = "grouped_mm"
    moe(torch.randn(10, 16))
    assert host == [None] and len(seen) == 2  # no host list at EP1; the lens are the bincount (device) tensor


def test_dispatch_rows_are_in_the_autocast_dtype_and_the_combine_accumulates_in_fp32(monkeypatch):
    moe = _moe()
    rows, index_add = [], torch.Tensor.index_add
    orig = tc.EXPERT_COMPUTE["loop"]
    monkeypatch.setitem(
        tc.EXPERT_COMPUTE,
        "loop",
        lambda x, c, wu, wd, lens=None: (rows.append(x.dtype), orig(x, c, wu, wd, lens))[1],
    )
    acc = []
    monkeypatch.setattr(
        torch.Tensor, "index_add", lambda self, *a, **k: (acc.append(self.dtype), index_add(self, *a, **k))[1]
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        moe(torch.randn(10, 16))
    assert rows == [torch.bfloat16] and acc == [torch.float32]


def test_one_local_expert_with_no_row_is_refused_with_the_turbo_764_message(fake_turbo):
    w_up, w_down = torch.zeros(1, 16, 24), torch.zeros(1, 12, 16)
    with pytest.raises(RuntimeError, match="#764"):
        tc.experts_grouped_mm(torch.zeros(0, 16), [0], w_up, w_down)
    out = tc.experts_grouped_mm(torch.randn(3, 16), [3], w_up, w_down)  # one expert with rows is fine
    assert out.shape == (3, 16)
    # several local experts, one of them empty: the documented multi-group path, not refused
    out = tc.experts_grouped_mm(torch.randn(3, 16), [3, 0], torch.zeros(2, 16, 24), torch.zeros(2, 12, 16))
    assert out.shape == (3, 16)


def test_require_grouped_mm_turns_any_import_failure_into_the_refusal(monkeypatch):
    def boom():
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(tc, "turbo_grouped_gemm", boom)
    with pytest.raises(ValueError, match="needs Primus-Turbo's grouped_gemm.*RuntimeError"):
        tc.require_grouped_mm()


def test_the_real_wrapper_forwards_the_documented_call(monkeypatch):
    import types

    calls = []

    def grouped_gemm(a, b, group_lens, group_offs=None, trans_b=False, **kw):
        calls.append((a.dtype, b.dtype, trans_b, kw))
        return a

    fake_ops = types.ModuleType("primus_turbo.pytorch.ops")
    fake_ops.grouped_gemm = grouped_gemm
    for name in ("primus_turbo", "primus_turbo.pytorch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", fake_ops)
    tc.turbo_grouped_gemm()(
        torch.zeros(2, 4, dtype=torch.bfloat16), torch.zeros(1, 4, 4), torch.tensor([2]), torch.tensor([0, 2])
    )
    assert calls == [(torch.bfloat16, torch.bfloat16, False, {})]  # weights follow the activation dtype


# ---------------------------------------------------------------- multi-process (gloo): EP2 / EP4 against the naive reference


@pytest.mark.parametrize("case", ["ep2_grouped", "ep4_grouped_aux_shared", "ep4_grouped_all_one"])
def test_grouped_mm_ep_equals_the_unsharded_reference(case):
    worker.spawn_case(case, None, 300)
