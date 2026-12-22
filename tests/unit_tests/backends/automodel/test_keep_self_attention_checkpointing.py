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

CPU only; needs torch. The tests marked ``requires_automodel`` also need
AutoModel's activation-checkpointing module; the ``wrap_blocks`` tests use a
stand-in for its two SAC set-up hooks, so they run without AutoModel.
"""

import types

import pytest

torch = pytest.importorskip("torch")
try:
    from nemo_automodel.components.distributed import (
        activation_checkpointing as helpers,
    )
except ImportError:
    helpers = None

from torch import nn  # noqa: E402

from primus.backends.automodel.distributed import (  # noqa: E402
    activation_checkpointing as ac,
)

CALLS = {"attn": 0}

requires_automodel = pytest.mark.skipif(helpers is None, reason="AutoModel is not installed")

# Stand-in for the two AutoModel hooks apply_keeping_self_attention calls (they add profiler and FSDP ops to
# SAC's ignore list; neither kind runs in these CPU tests).
TOY_HELPERS = types.SimpleNamespace(
    ensure_profiler_ops_sac_ignored=lambda: None, ensure_fsdp_ops_sac_ignored=lambda: None
)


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
    def __init__(self, cross=False, n=2, dim=16, extra=0):
        super().__init__()
        self.blocks = nn.ModuleList(_Block(dim, cross) for _ in range(n))
        if extra:
            self.extra = nn.ModuleList(_Block(dim, cross) for _ in range(extra))

    def forward(self, x, context):
        for block in [*self.blocks, *getattr(self, "extra", ())]:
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


@requires_automodel
def test_self_attention_runs_once_with_unchanged_gradients():
    reference, full, keep = _models(cross=False)
    calls_ref, grads_ref = _run(reference)
    calls_full, grads_full = _run(full)
    calls_keep, grads_keep = _run(keep)
    assert (calls_ref, calls_full, calls_keep) == (2, 4, 2)
    for g_ref, g_keep, g_full in zip(grads_ref, grads_keep, grads_full):
        torch.testing.assert_close(g_keep, g_ref)
        torch.testing.assert_close(g_full, g_ref)


@requires_automodel
def test_cross_attention_is_recomputed():
    _, full, keep = _models(cross=True)
    assert _run(full)[0] == 4
    assert _run(keep)[0] == 4


@requires_automodel
def test_wrappers_are_compiled_inside():
    """Unmarked, so AutoModel's per-layer compile compiles the block inside each wrapper, as under full AC."""
    _, _, keep = _models(cross=False)
    assert not any(getattr(b, helpers.SELECTIVE_AC_WRAPPER_FLAG, False) for b in keep.blocks)


@requires_automodel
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


def _wrapped(model, attr="blocks"):
    return [hasattr(b, "_checkpoint_wrapped_module") for b in getattr(model, attr)]


def _keep(model, wrap_blocks=None, block_attrs=("blocks",), **kwargs):
    return ac.apply_keeping_self_attention(
        TOY_HELPERS, model, block_attrs, log_prefix="[test]", wrap_blocks=wrap_blocks, **kwargs
    )


def _wrap_log(caplog):
    return [r.getMessage() for r in caplog.records if " FULL activation checkpointing " in r.getMessage()]


def _pair(**kwargs):
    torch.manual_seed(0)
    reference = _Model(**kwargs)
    keep = _Model(**kwargs)
    keep.load_state_dict(reference.state_dict())
    return reference, keep


def test_wrap_blocks_wraps_only_the_first_n_and_says_so(caplog):
    reference, keep = _pair(n=4)
    with caplog.at_level("INFO"):
        assert _keep(keep, 3) == (ac.MODE_KEEP_SELF_ATTENTION, 3)
    assert _wrapped(keep) == [True, True, True, False]
    assert _wrap_log(caplog) == [
        "[test] wrapped 3 of 4 blocks with FULL activation checkpointing that keeps the self-attention outputs"
    ]
    calls_ref, grads_ref = _run(reference)
    calls_keep, grads_keep = _run(keep)
    assert calls_keep == calls_ref == 4, "kept attention runs once per block, wrapped or not"
    for g_ref, g_keep in zip(grads_ref, grads_keep):
        torch.testing.assert_close(g_keep, g_ref)


def test_wrap_blocks_counts_across_block_lists_in_order(caplog):
    reference, keep = _pair(n=3, extra=2)
    with caplog.at_level("INFO"):
        assert _keep(keep, 4, block_attrs=("blocks", "extra")) == (ac.MODE_KEEP_SELF_ATTENTION, 4)
    assert _wrapped(keep) == [True, True, True]
    assert _wrapped(keep, "extra") == [True, False]
    assert "wrapped 4 of 5 blocks" in _wrap_log(caplog)[0]
    calls_ref, grads_ref = _run(reference)
    calls_keep, grads_keep = _run(keep)
    assert calls_keep == calls_ref == 5
    for g_ref, g_keep in zip(grads_ref, grads_keep):
        torch.testing.assert_close(g_keep, g_ref)


@pytest.mark.parametrize("unset", [None, 0])
def test_unset_or_zero_wrap_blocks_wraps_every_block_with_the_original_log_line(caplog, unset):
    model = _Model(n=2)
    with caplog.at_level("INFO"):
        assert _keep(model, unset) == (ac.MODE_KEEP_SELF_ATTENTION, 2)
    assert _wrapped(model) == [True, True]
    assert _wrap_log(caplog) == [
        "[test] wrapped 2 blocks with FULL activation checkpointing that keeps the self-attention outputs"
    ]


def test_wrap_blocks_all_blocks_wraps_the_same_blocks_as_unset():
    full, same = _Model(n=3), _Model(n=3)
    assert _keep(full) == _keep(same, 3) == (ac.MODE_KEEP_SELF_ATTENTION, 3)
    assert _wrapped(full) == _wrapped(same) == [True, True, True]


@pytest.mark.parametrize("bad", [-1, 5, True, 2.5, "3"])
def test_a_bad_wrap_blocks_is_refused_before_any_wrap(bad):
    model = _Model(n=4)
    with pytest.raises(ValueError, match=r"^my\.key must be"):
        _keep(model, bad, setting="my.key")
    assert _wrapped(model) == [False] * 4


@pytest.mark.parametrize("value, expected", [(None, None), (0, None), (1, 1), (4, 4)])
def test_check_wrap_blocks_accepts_unset_zero_and_one_to_the_block_count(value, expected):
    model = _Model(n=4)
    assert ac.check_wrap_blocks(model, ("blocks",), value) == expected
    assert _wrapped(model) == [False] * 4


@pytest.mark.parametrize("bad", [-1, 5, True, 2.5])
def test_check_wrap_blocks_refuses_with_the_setting_name(bad):
    with pytest.raises(ValueError, match=r"^primus_wan\.ac_wrap_blocks must be"):
        ac.check_wrap_blocks(_Model(n=4), ("blocks",), bad, setting="primus_wan.ac_wrap_blocks")


def test_wrap_blocks_on_a_model_without_blocks_is_reported_not_applied(caplog):
    with caplog.at_level("WARNING"):
        assert _keep(nn.Module(), 999) == (ac.MODE_NO_BLOCKS, 0)
    assert "nothing checkpointed (wrap_blocks=999 not applied)" in caplog.text
    with pytest.raises(ValueError, match="wrap_blocks must be"):
        _keep(nn.Module(), -1)


def test_a_partly_wrapped_model_compiles_and_keeps_the_attention():
    """Per-layer compile as AutoModel does it: the block inside a wrapper, a plain block as it is."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    reference, keep = _pair(n=3)
    _keep(keep, 2)
    for block in keep.blocks:
        getattr(block, "_checkpoint_wrapped_module", block).compile()
    calls_ref, grads_ref = _run(reference)
    calls_keep, grads_keep = _run(keep)
    assert counters["stats"]["unique_graphs"] >= 1
    assert not counters["graph_break"]
    assert calls_keep == calls_ref == 3
    for g_ref, g_keep in zip(grads_ref, grads_keep):
        torch.testing.assert_close(g_keep, g_ref)


def test_is_self_attention():
    q = torch.empty(2, 12, 4, 8)
    assert ac.is_self_attention((q, torch.empty(2, 12, 4, 8)))
    assert not ac.is_self_attention((q, torch.empty(2, 5, 4, 8)))
    assert not ac.is_self_attention((q,))


@requires_automodel
def test_a_run_that_keeps_no_attention_is_reported_once(caplog):
    """Cross-attention only: nothing is kept, so the run is plain full activation checkpointing, and it says so."""
    _, _, keep = _models(cross=True)
    with caplog.at_level("WARNING"):
        _run(keep)
        _run(keep)
    assert sum("kept no attention output" in r.getMessage() for r in caplog.records) == 1


@requires_automodel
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
