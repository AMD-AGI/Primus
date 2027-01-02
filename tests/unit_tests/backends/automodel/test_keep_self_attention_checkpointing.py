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

Under context parallelism with compiled blocks the recompute must also run
with the training thread's compile config overrides. The context-parallel
tests give the toy model a stand-in ``_parallel_config.context_parallel_config``
(or none), say whether the blocks are compiled, and run the backward on another
thread, as autograd's device threads do.

CPU only; needs torch. The tests marked ``requires_automodel`` also need
AutoModel's activation-checkpointing module; the ``wrap_blocks`` and
context-parallel tests use a stand-in for its two SAC set-up hooks, so they
run without AutoModel.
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
    yield
    # A context-parallel apply wraps Inductor's tuning methods process-wide.
    ac.uninstall_tuning_outside_checkpoint()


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


def _with_parallel_config(model, parallel_config):
    if parallel_config is not None:
        model._parallel_config = parallel_config
    return model


def _context_fn(wrapper):
    return wrapper.checkpoint_fn.keywords["context_fn"]


CP = types.SimpleNamespace(context_parallel_config=object())
# (parallel config, enable_compile, whether the CP workarounds are on)
PARALLEL_CONFIGS = [
    pytest.param(None, True, False, id="no-parallel-config"),
    pytest.param(
        types.SimpleNamespace(context_parallel_config=None), True, False, id="no-context-parallelism"
    ),
    pytest.param(CP, False, False, id="context-parallelism-uncompiled"),
    pytest.param(CP, True, True, id="context-parallelism-compiled"),
]


@pytest.mark.parametrize("parallel_config, enable_compile, carry", PARALLEL_CONFIGS)
def test_the_recompute_carries_the_compile_config_only_under_context_parallelism(
    monkeypatch, caplog, parallel_config, enable_compile, carry
):
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        create_selective_checkpoint_contexts,
    )

    requested = []
    make = ac.make_keep_self_attention_context_fn

    def spy(*args, **kwargs):
        requested.append(kwargs.get("carry_compile_config"))
        return make(*args, **kwargs)

    monkeypatch.setattr(ac, "make_keep_self_attention_context_fn", spy)
    model = _with_parallel_config(_Model(n=2), parallel_config)
    with caplog.at_level("INFO"):
        assert _keep(model, enable_compile=enable_compile) == (ac.MODE_KEEP_SELF_ATTENTION, 2)
    assert requested == [carry]
    assert (
        sum(
            "context parallelism: each recompute runs with the training thread's compile config"
            in r.getMessage()
            for r in caplog.records
        )
        == carry
    )

    plain_recompute = type(
        create_selective_checkpoint_contexts(lambda *a, **k: CheckpointPolicy.PREFER_RECOMPUTE)[1]
    )
    for block in model.blocks:
        _, recompute_ctx = _context_fn(block)()
        assert isinstance(recompute_ctx, ac._with_config_overrides) is carry
        assert type(recompute_ctx.inner if carry else recompute_ctx) is plain_recompute


def test_a_region_entered_without_grad_reads_no_compile_config(monkeypatch):
    """torch calls ``context_fn`` before it checks grad; a region with grad off has no recompute to carry to."""
    model = _with_parallel_config(_Model(n=2), CP)
    _keep(model, enable_compile=True)
    read = []
    snapshot = ac._compile_config_overrides
    monkeypatch.setattr(ac, "_compile_config_overrides", lambda: read.append(1) or snapshot())
    context_fn = _context_fn(model.blocks[0])
    with torch.no_grad():
        _, recompute_ctx = context_fn()
    assert not isinstance(recompute_ctx, ac._with_config_overrides) and read == []
    _, recompute_ctx = context_fn()
    assert isinstance(recompute_ctx, ac._with_config_overrides) and read == [1]


@pytest.mark.parametrize("parallel_config, enable_compile, carry", PARALLEL_CONFIGS)
def test_the_tuning_patch_is_installed_only_under_context_parallelism(parallel_config, enable_compile, carry):
    pytest.importorskip("torch._inductor.runtime.triton_heuristics")
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    ac.uninstall_tuning_outside_checkpoint()
    before = {name: CachingAutotuner.__dict__.get(name) for name in ac._TUNING_METHODS}
    _keep(_with_parallel_config(_Model(n=2), parallel_config), enable_compile=enable_compile)
    after = {name: CachingAutotuner.__dict__.get(name) for name in ac._TUNING_METHODS}
    for name, original in before.items():
        if original is None:
            continue
        if carry:
            assert after[name] is not original and after[name].__wrapped__ is original
        else:
            assert after[name] is original


def test_a_tuning_patch_that_cannot_install_is_reported_once(monkeypatch, caplog):
    monkeypatch.setattr(ac, "install_tuning_outside_checkpoint", lambda: False)
    monkeypatch.setattr(ac, "_TUNING_WARNED", False)
    with caplog.at_level("INFO"):
        _keep(_with_parallel_config(_Model(n=2), CP), enable_compile=True)
        _keep(_with_parallel_config(_Model(n=2), CP), enable_compile=True)
    warnings = [
        r for r in caplog.records if r.levelname == "WARNING" and "could not be moved" in r.getMessage()
    ]
    assert len(warnings) == 1


@pytest.mark.parametrize("parallel_config, enable_compile, carry", PARALLEL_CONFIGS)
def test_overrides_reach_a_recompute_on_another_thread(caplog, parallel_config, enable_compile, carry):
    """The forward runs with an override on this thread; the backward (and so the recompute) runs on another thread
    that has none, as on autograd's device threads. The recompute sees the override only under context parallelism
    with compiled blocks, the other thread is left without it afterwards, and the gradients are those of the
    unchecked model."""
    import threading

    compiler_config = torch.compiler.config
    if "compile_on_one_rank" not in compiler_config._config:
        pytest.skip("this PyTorch build has no torch.compiler.config.compile_on_one_rank")
    reference, keep = _pair(n=2)
    _keep(_with_parallel_config(keep, parallel_config), enable_compile=enable_compile)
    training_thread = threading.get_ident()
    seen = []
    keep.blocks[0]._checkpoint_wrapped_module.q.register_forward_pre_hook(
        lambda module, args: seen.append(
            (
                "training" if threading.get_ident() == training_thread else "other",
                compiler_config.compile_on_one_rank,
            )
        )
    )

    torch.manual_seed(1)
    x = torch.randn(2, 12, 16, requires_grad=True)
    context = torch.randn(2, 5, 16)
    with compiler_config.patch(compile_on_one_rank=True):
        loss = keep(x, context).square().sum()
    assert compiler_config.compile_on_one_rank is False

    result = {}

    def backward():
        try:
            loss.backward()
            result["after"] = compiler_config.compile_on_one_rank
        except Exception as exc:  # re-raised below
            result["error"] = exc

    with caplog.at_level("INFO"):
        worker = threading.Thread(target=backward)
        worker.start()
        worker.join()
    if "error" in result:
        raise result["error"]

    assert seen == [("training", True), ("other", carry)]
    assert result["after"] is False
    reported = [
        r for r in caplog.records if "the first recompute on another thread ran with" in r.getMessage()
    ]
    assert len(reported) == carry

    x_ref = x.detach().clone().requires_grad_()
    reference(x_ref, context).square().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    for p_keep, p_ref in zip(keep.parameters(), reference.parameters()):
        torch.testing.assert_close(p_keep.grad, p_ref.grad)
