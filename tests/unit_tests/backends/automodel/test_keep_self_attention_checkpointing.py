###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for full activation checkpointing that keeps the self-attention outputs.

WHY THIS TEST EXISTS:
  The point of the policy is that the attention forward runs once per step
  instead of twice, with the gradients unchanged. Neither shows in a loss
  curve: a policy that saves nothing is just full AC, and one that saves the
  wrong op only costs memory. So these tests count the attention forward calls
  directly, on a toy block whose attention is a custom op inside an autograd
  function -- the shape of Primus-Turbo's flash attention -- and compare the
  gradients with an unchecked run.

CPU only; needs torch and AutoModel's activation-checkpointing module.
"""

import pytest

torch = pytest.importorskip("torch")
helpers = pytest.importorskip("nemo_automodel.components.distributed.activation_checkpointing")

from torch import nn  # noqa: E402

from primus.backends.automodel.distributed import (  # noqa: E402
    activation_checkpointing as ac,
)

CALLS = {"attn": 0}


def _attention(q, k, v):
    return torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1) @ v


@torch.library.custom_op("primus_ac_test::attn_fwd", mutates_args=())
def attn_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    CALLS["attn"] += 1
    return _attention(q, k, v)


@attn_fwd.register_fake
def _attn_fwd_fake(q, k, v):
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


class _Attention(torch.autograd.Function):
    """A custom forward op inside an autograd function, like Turbo's FlashAttnFunc."""

    @staticmethod
    def forward(ctx, q, k, v):
        out = torch.ops.primus_ac_test.attn_fwd(q, k, v)
        ctx.save_for_backward(q, k, v)
        return out

    @staticmethod
    def backward(ctx, grad):
        # Written out (no torch.autograd.grad, which torch.compile cannot trace inside a checkpoint).
        q, k, v = ctx.saved_tensors
        scale = q.shape[-1] ** -0.5
        p = torch.softmax(q @ k.transpose(-1, -2) * scale, dim=-1)
        dp = grad @ v.transpose(-1, -2)
        ds = p * (dp - (dp * p).sum(dim=-1, keepdim=True)) * scale
        return ds @ k, ds.transpose(-1, -2) @ q, p.transpose(-1, -2) @ grad


class _Block(nn.Module):
    def __init__(self, dim, cross):
        super().__init__()
        self.cross = cross
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, context):
        k, v = self.kv(context if self.cross else x).chunk(2, dim=-1)
        return x + self.out(_Attention.apply(self.q(x), k, v))


class _Model(nn.Module):
    def __init__(self, cross=False, n=2, dim=16):
        super().__init__()
        self.blocks = nn.ModuleList(_Block(dim, cross) for _ in range(n))

    def forward(self, x, context):
        for block in self.blocks:
            x = block(x, context)
        return x


@pytest.fixture(autouse=True)
def _test_op(monkeypatch):
    monkeypatch.setattr(ac, "ATTENTION_FORWARD_OPS", ("primus_ac_test.attn_fwd",))
    CALLS["attn"] = 0


def _run(model):
    torch.manual_seed(1)
    x = torch.randn(2, 12, 16, requires_grad=True)
    context = torch.randn(2, 5, 16)
    CALLS["attn"] = 0
    model(x, context).square().sum().backward()
    grads = [x.grad] + [p.grad for p in model.parameters()]
    return CALLS["attn"], grads


def _models(cross):
    torch.manual_seed(0)
    reference = _Model(cross)
    full, keep = _Model(cross), _Model(cross)
    full.load_state_dict(reference.state_dict())
    keep.load_state_dict(reference.state_dict())
    helpers.apply_full_layer_checkpointing_to_layers(full, list(full.blocks))
    mode, count = ac.apply_keeping_self_attention(helpers, keep, ("blocks",), log_prefix="[test]")
    assert (mode, count) == (ac.MODE_KEEP_SELF_ATTENTION, 2)
    return reference, full, keep


def test_self_attention_runs_once_with_unchanged_gradients():
    reference, full, keep = _models(cross=False)
    calls_ref, grads_ref = _run(reference)
    calls_full, grads_full = _run(full)
    calls_keep, grads_keep = _run(keep)
    assert (calls_ref, calls_full, calls_keep) == (2, 4, 2)
    for g_ref, g_keep, g_full in zip(grads_ref, grads_keep, grads_full):
        torch.testing.assert_close(g_keep, g_ref)
        torch.testing.assert_close(g_full, g_ref)


def test_cross_attention_is_recomputed():
    _, full, keep = _models(cross=True)
    assert _run(full)[0] == 4
    assert _run(keep)[0] == 4


def test_wrappers_are_compiled_inside():
    """Unmarked, so AutoModel's per-layer compile compiles the block inside each wrapper, as under full AC."""
    _, _, keep = _models(cross=False)
    assert not any(getattr(b, helpers.SELECTIVE_AC_WRAPPER_FLAG, False) for b in keep.blocks)


def test_compiles_and_keeps_the_attention_under_torch_compile():
    """Compiled the way AutoModel compiles unmarked wrappers (the block inside): the compiled block still calls the
    attention op through the dispatcher, so it runs once per block, with no graph break."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    reference, _, keep = _models(cross=False)
    for block in keep.blocks:
        block._checkpoint_wrapped_module.compile()
    calls_ref, grads_ref = _run(reference)
    calls_keep, grads_keep = _run(keep)
    assert counters["stats"]["unique_graphs"] >= 1
    assert not counters["graph_break"]
    assert calls_keep == calls_ref == 2
    for g_ref, g_keep in zip(grads_ref, grads_keep):
        torch.testing.assert_close(g_keep, g_ref)


def _wrapped(model):
    return [hasattr(b, "_checkpoint_wrapped_module") for b in model.blocks]


def test_wrap_blocks_wraps_only_the_first_n_and_says_so(caplog):
    reference = _Model(n=4)
    keep = _Model(n=4)
    keep.load_state_dict(reference.state_dict())
    with caplog.at_level("INFO"):
        mode, count = ac.apply_keeping_self_attention(
            helpers, keep, ("blocks",), log_prefix="[test]", wrap_blocks=3
        )
    assert (mode, count) == (ac.MODE_KEEP_SELF_ATTENTION, 3)
    assert _wrapped(keep) == [True, True, True, False]
    assert "wrapped 3 of 4 blocks" in caplog.text
    calls_ref, grads_ref = _run(reference)
    calls_keep, grads_keep = _run(keep)
    assert calls_keep == calls_ref == 4, "kept attention runs once per block, wrapped or not"
    for g_ref, g_keep in zip(grads_ref, grads_keep):
        torch.testing.assert_close(g_keep, g_ref)


def test_wrap_blocks_all_blocks_is_the_same_as_unset():
    full, same = _Model(n=3), _Model(n=3)
    ac.apply_keeping_self_attention(helpers, full, ("blocks",), log_prefix="[test]")
    assert ac.apply_keeping_self_attention(
        helpers, same, ("blocks",), log_prefix="[test]", wrap_blocks=3
    ) == (ac.MODE_KEEP_SELF_ATTENTION, 3)
    assert _wrapped(full) == _wrapped(same) == [True, True, True]


def test_unset_wrap_blocks_keeps_the_original_log_line(caplog):
    with caplog.at_level("INFO"):
        ac.apply_keeping_self_attention(helpers, _Model(n=2), ("blocks",), log_prefix="[test]")
    assert (
        "[test] wrapped 2 blocks with FULL activation checkpointing that keeps the self-attention"
        in caplog.text
    )
    assert " of " not in caplog.text


@pytest.mark.parametrize("bad", [0, -1, 5])
def test_wrap_blocks_outside_one_to_the_block_count_is_refused_before_any_wrap(bad):
    model = _Model(n=4)
    with pytest.raises(ValueError, match="between 1 and the number of blocks \\(4\\)"):
        ac.apply_keeping_self_attention(helpers, model, ("blocks",), log_prefix="[test]", wrap_blocks=bad)
    assert _wrapped(model) == [False] * 4


def test_is_self_attention():
    q = torch.empty(2, 12, 4, 8)
    assert ac.is_self_attention((q, torch.empty(2, 12, 4, 8)))
    assert not ac.is_self_attention((q, torch.empty(2, 5, 4, 8)))
    assert not ac.is_self_attention((q,))


def test_a_run_that_keeps_no_attention_is_reported_once(caplog):
    """Cross-attention only: nothing is kept, so the run is plain full activation checkpointing, and it says so."""
    _, _, keep = _models(cross=True)
    with caplog.at_level("WARNING"):
        _run(keep)
        _run(keep)
    assert sum("kept no attention output" in r.getMessage() for r in caplog.records) == 1


def test_a_run_that_keeps_attention_is_not_reported(caplog):
    _, _, keep = _models(cross=False)
    with caplog.at_level("WARNING"):
        _run(keep)
        _run(keep)
    assert not any("kept no attention output" in r.getMessage() for r in caplog.records)


def test_flash_attn_forwards_are_in_the_save_set():
    """diffusers' ``flash`` backend calls flash-attn's custom forward ops; they must resolve where flash-attn exists."""
    for path in ac._FLASH_ATTN_FORWARD_OPS:
        assert path.startswith("flash_attn.")
    try:
        import flash_attn  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"flash_attn unavailable: {exc}")
    assert ac.resolve_ops(ac._FLASH_ATTN_FORWARD_OPS)
