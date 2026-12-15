###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests: a compiled block inside a keep-policy wrapper hands the recompute the kept output it computed.

WHY THIS TEST EXISTS:
  The keep policy (``apply_keeping_self_attention``) runs eagerly around each compiled block and holds the
  tensor a kept op returned. Inductor sees that tensor die inside the block and, with its in-place and buffer
  reuse on, may write a later kernel's result into it: a kept projection followed by its bias add and an
  activation got ``out + bias`` written into the kept output, and the recompute added the bias again. The loss
  barely moves over a short run, so only a gradient comparison shows it. The policy compiles each wrapped
  block with both reuses off. The GPU tests check the gradients for an in-place case, a buffer-reuse case and
  a consumed scale output, each with a canary that compiles the same block without the fix and must get
  different gradients (so the test cannot pass vacuously on an Inductor that stops reusing). The fix applies
  only when a kept op is declared exposed to the reuse (``reuse_exposed_ops``). The CPU tests check the compile
  options, that keeps without an exposed op and plain full and selective AC leave Inductor's settings alone, and
  that the instance compile survives a deep copy.

Needs torch and AutoModel's activation-checkpointing module; the gradient test needs a GPU.
"""

import copy

import pytest

torch = pytest.importorskip("torch")
helpers = pytest.importorskip("nemo_automodel.components.distributed.activation_checkpointing")

import torch._inductor.config as inductor_config  # noqa: E402
from torch import nn  # noqa: E402

from primus.backends.automodel.distributed import (  # noqa: E402
    activation_checkpointing as ac,
)

KEPT_OPS = ("primus_ac_reuse_test::two_output_linear.default",)  # torch's name form, as Turbo exports


@torch.library.custom_op("primus_ac_reuse_test::two_output_linear", mutates_args=())
def two_output_linear(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x @ weight.T`` and a scalar, like a delayed-scaling FP8 linear that also returns its scale (bias
    added outside the op)."""
    return x @ weight.t(), x.abs().amax()


@two_output_linear.register_fake
def _two_output_linear_fake(x, weight):
    return x.new_empty((*x.shape[:-1], weight.shape[0])), x.new_empty(())


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad, _):
    x, weight = ctx.saved_tensors
    return grad @ weight, grad.t() @ x


two_output_linear.register_autograd(_backward, setup_context=_setup_context)


class _Block(nn.Module):
    """A kept projection with its bias added outside the op, then GELU and a down-projection.

    ``inplace``: the bias add + GELU is fused in place into the kept output. ``reuse_gemm`` / ``reuse_pointwise``:
    after the kept output died, a GEMM (an extern kernel writing through ``out=``) or a pointwise kernel
    allocates a tensor of its size. ``scale``: the op's scale output is consumed by the block as well.
    """

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.attn1 = nn.Module()
        self.up = nn.Linear(64, 256)
        self.down = nn.Linear(256, 64)
        if variant == "reuse_gemm":
            self.up2 = nn.Linear(64, 256, bias=False)
        if variant.startswith("reuse"):
            self.down2 = nn.Linear(256, 64, bias=False)

    def forward(self, x):
        out, scale = torch.ops.primus_ac_reuse_test.two_output_linear(x, self.up.weight)
        h = nn.functional.gelu(out + self.up.bias, approximate="tanh")
        if self.variant == "scale":
            h = h * (scale / (scale + 1.0))
        y = self.down(h)
        if self.variant == "reuse_gemm":
            y = y + self.down2(nn.functional.gelu(self.up2(y), approximate="tanh"))
        elif self.variant == "reuse_pointwise":
            y = y + self.down2(torch.sin(y.repeat(1, 4)))
        return x + y


class _Model(nn.Module):
    def __init__(self, variant="inplace"):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(variant), _Block(variant)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@pytest.fixture
def reuse_on(monkeypatch):
    """Inductor's defaults, restored after the test."""
    monkeypatch.setattr(inductor_config, "inplace_buffers", True)
    monkeypatch.setattr(inductor_config, "allow_buffer_reuse", True)


def _compile_options(monkeypatch, module):
    """The keyword arguments ``module.compile()`` passes to torch.compile (nothing is compiled)."""
    seen = {}

    def fake_compile(fn, **kwargs):
        seen.update(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    module.compile()
    return seen


def test_an_exposed_kept_op_compiles_the_wrapped_blocks_without_reuse(reuse_on, monkeypatch):
    model = _Model()
    ac.apply_keeping_self_attention(
        helpers, model, ("blocks",), log_prefix="[test]", extra_ops=KEPT_OPS, reuse_exposed_ops=KEPT_OPS
    )
    # the process-wide config is left alone
    assert inductor_config.inplace_buffers and inductor_config.allow_buffer_reuse
    inner = model.blocks[0]._checkpoint_wrapped_module
    assert _compile_options(monkeypatch, inner)["options"] == ac.KEEP_SAFE_INDUCTOR_OPTIONS


def test_keeps_without_an_exposed_op_leave_inductor_alone(reuse_on, monkeypatch):
    """Kept outputs that the block's backward saves (or the block returns) are never reused: no options."""
    model = _Model()
    ac.apply_keeping_self_attention(helpers, model, ("blocks",), log_prefix="[test]", extra_ops=KEPT_OPS)
    for block in model.blocks:
        inner = block._checkpoint_wrapped_module
        assert "compile" not in vars(inner)
        assert "options" not in _compile_options(monkeypatch, inner)


def test_an_exposed_op_must_be_kept():
    with pytest.raises(ValueError, match="extra_ops"):
        ac.apply_keeping_self_attention(
            helpers, _Model(), ("blocks",), log_prefix="[test]", reuse_exposed_ops=KEPT_OPS
        )
    # either name form names the same op
    ac.apply_keeping_self_attention(
        helpers,
        _Model(),
        ("blocks",),
        log_prefix="[test]",
        extra_ops=("primus_ac_reuse_test.two_output_linear",),
        reuse_exposed_ops=KEPT_OPS,
    )


def test_keep_compile_options_merge_with_options_and_mode(monkeypatch):
    module = nn.Linear(4, 4)
    ac.compile_keeping_outputs_intact(module)
    seen = {}
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: seen.update(kw) or fn)
    module.compile(options={"max_autotune": True})
    assert seen["options"] == {"max_autotune": True, **ac.KEEP_SAFE_INDUCTOR_OPTIONS}
    seen.clear()
    module.compile(backend="aot_eager")
    assert "options" not in seen
    seen.clear()
    module.compile(mode="max-autotune")  # torch.compile takes mode or options: the mode becomes options
    assert "mode" not in seen
    assert seen["options"] == {
        **torch._inductor.list_mode_options("max-autotune"),
        **ac.KEEP_SAFE_INDUCTOR_OPTIONS,
    }


def test_keep_safe_compile_survives_a_deep_copy(monkeypatch):
    """The instance compile is a bound method, so a deep copy (an EMA or eval copy) compiles itself, not the
    original, with the keep-safe options."""
    module = nn.Linear(4, 4)
    ac.compile_keeping_outputs_intact(module)
    clone = copy.deepcopy(module)
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append((fn, kw)) or fn)
    clone.compile()
    ((fn, kwargs),) = compiled
    assert fn.__self__ is clone
    assert kwargs["options"] == ac.KEEP_SAFE_INDUCTOR_OPTIONS


@pytest.mark.parametrize("value", ["full", "selective"])
def test_plain_full_and_selective_ac_leave_inductor_alone(reuse_on, monkeypatch, value):
    model = _Model()
    ac.apply(helpers, model, ("blocks",), value, log_prefix="[test]")
    assert inductor_config.inplace_buffers and inductor_config.allow_buffer_reuse
    for block in model.blocks:
        inner = getattr(block, "_checkpoint_wrapped_module", block)
        assert "compile" not in vars(inner)
        assert "options" not in _compile_options(monkeypatch, inner)


def _grads(model, x):
    x = x.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    model(x).float().square().sum().backward()
    return [x.grad] + [p.grad for p in model.parameters()]


# (variant, inplace_buffers, allow_buffer_reuse) as Inductor's config when the blocks compile
GPU_CASES = [
    ("inplace", True, True),
    ("reuse_gemm", False, True),
    ("reuse_pointwise", False, True),
    ("scale", True, True),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("variant,inplace,reuse", GPU_CASES, ids=[c[0] for c in GPU_CASES])
def test_a_compiled_block_hands_back_the_kept_output_it_computed(monkeypatch, variant, inplace, reuse):
    """Inner-compiled blocks under the keep policy: gradients bit-identical to the same blocks compiled without
    checkpointing, in as many graphs. Canary: the same blocks compiled without the fix go wrong, so Inductor
    still overwrites the kept output in this block and the check above is not vacuous. They go wrong silently
    (different gradients) when an Inductor kernel writes the buffer, or loudly (SAC's mutation check) when an
    extern kernel writes it through ``out=``, which bumps the version counter."""
    monkeypatch.setattr(inductor_config, "inplace_buffers", inplace)
    monkeypatch.setattr(inductor_config, "allow_buffer_reuse", reuse)
    from torch._dynamo.utils import counters

    torch.manual_seed(0)
    reference = _Model(variant).to("cuda", torch.bfloat16)
    x = torch.randn(512, 64, device="cuda", dtype=torch.bfloat16)

    def run(fixed):
        torch._dynamo.reset()
        counters.clear()
        model = _Model(variant).to("cuda", torch.bfloat16)
        model.load_state_dict(reference.state_dict())
        if fixed is None:  # no checkpointing
            for block in model.blocks:
                block.compile()
        else:
            ac.apply_keeping_self_attention(
                helpers,
                model,
                ("blocks",),
                log_prefix="[test]",
                extra_ops=KEPT_OPS,
                reuse_exposed_ops=KEPT_OPS,
            )
            for block in model.blocks:
                inner = block._checkpoint_wrapped_module
                # as AutoModel's per-layer compile does for plain wrappers; the canary skips the instance compile
                (inner.compile if fixed else type(inner).compile.__get__(inner))()
        grads = _grads(model, x)
        return grads, counters["stats"]["unique_graphs"]

    try:
        want, want_graphs = run(None)
        got, got_graphs = run(True)
        try:
            canary_wrong = not all(torch.equal(c, w) for c, w in zip(run(False)[0], want))
        except RuntimeError as e:
            canary_wrong = "has been mutated" in str(e)
            if not canary_wrong:
                raise
    finally:
        torch._dynamo.reset()
    for g, w in zip(got, want):
        assert torch.equal(g, w)
    assert got_graphs == want_graphs, "the keep-safe options made the blocks compile more graphs"
    assert canary_wrong, (
        "canary: without the fix the gradients are right too, so Inductor no longer overwrites the kept output "
        "in this block; find a block that still triggers it"
    )


@pytest.mark.parametrize("form", ["::", "."])
def test_resolve_ops_reads_both_name_forms(form):
    mm, custom = torch.ops.aten.mm, torch.ops.primus_ac_reuse_test.two_output_linear
    every_mm = frozenset(getattr(mm, o) for o in mm.overloads())
    assert ac.resolve_ops([f"aten{form}mm"]) == every_mm
    assert ac.resolve_ops([f"aten{form}mm.default"]) == {mm.default}
    assert ac.resolve_ops([f"primus_ac_reuse_test{form}two_output_linear"]) == {custom.default}


def test_resolve_ops_warns_for_a_missing_kept_op(caplog):
    names = ["primus_turbo::no_such_op", "no_such_namespace.op", "aten::mm.no_such_overload", "aten"]
    with caplog.at_level("WARNING"):
        assert ac.resolve_ops(names) == frozenset()
    assert not caplog.records
    with caplog.at_level("WARNING"):
        assert ac.resolve_ops(names, warn_missing=True) == frozenset()
    assert len(caplog.records) == len(names)
    assert all(repr(n) in r.getMessage() for n, r in zip(names, caplog.records))


def _exported_keep_lists():
    """Every keep-list constant Primus defines, and those of the installed Primus-Turbo (``*_KEPT_OPS``)."""
    lists = {}
    from primus.backends.automodel.models.wan import ffn_down_fused, kept_linear

    lists["kept_linear.KEPT_LINEAR_OPS"] = kept_linear.KEPT_LINEAR_OPS
    lists["ffn_down_fused.KEPT_OPS"] = ffn_down_fused.KEPT_OPS
    try:
        import primus_turbo.pytorch.ops as turbo_ops
    except Exception:  # noqa: BLE001
        # at collection time: a Turbo that fails to import (no GPU) must not fail the module
        return lists
    for attr in dir(turbo_ops):
        if attr.endswith("_KEPT_OPS"):
            lists[f"primus_turbo.pytorch.ops.{attr}"] = getattr(turbo_ops, attr)
    return lists


@pytest.mark.parametrize("constant", sorted(_exported_keep_lists()))
def test_every_exported_keep_list_resolves(constant):
    names = _exported_keep_lists()[constant]
    if constant == "ffn_down_fused.KEPT_OPS" and not hasattr(
        torch.ops.primus_turbo, "ffn_down_gated_residual"
    ):
        try:
            import primus_turbo.pytorch.ops  # noqa: F401
        except Exception:  # noqa: BLE001
            pytest.skip("Primus-Turbo is not installed or does not import here")
        pytest.skip("the installed Primus-Turbo predates ffn_down_gated_residual")
    for name in names:
        assert ac.resolve_ops([name]), f"{constant}: {name!r} does not resolve"
