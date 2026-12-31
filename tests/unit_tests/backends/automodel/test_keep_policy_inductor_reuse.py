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
  block with both reuses off unless every kept op is declared safe (``reuse_safe_ops``). The GPU tests check the
  gradients for an in-place case, a buffer-reuse case and a consumed scale output, each with a canary that
  compiles the same block without the fix and must get different gradients (so the test cannot pass vacuously on
  an Inductor that stops reusing). Each declaration (the BF16 and FP8 kept linears, the fused FFN
  down-projection) is checked here on real Wan blocks, narrow and at a Wan model's width, with Inductor's reuse
  on: gradients bit-identical, the kept ops and
  the self-attention forward run once (so the attention-only case does not pass on gradients alone), and every
  output of a declared kept op leaves the compiled forward (what makes it safe at any shape).
  An undeclared kept op on a Wan block shows both checks biting: its output stays inside the compiled forward, and
  without the fix its gradients deviate from the same blocks compiled without checkpointing by well more than
  rounding. The CPU tests check the compile options, that AutoModel's per-layer compile passes them (and the hook
  logs once), that keeps declared safe and plain full and selective AC leave Inductor's settings alone, that only
  the wrapped blocks compile keep-safe, that another backend gets no options and a warning, and that the instance
  compile and a routed linear's forward survive a deep copy and pickling.

Needs torch. AutoModel only for the tests of its own paths (its per-layer compile, plain full and selective AC); the
others use a stand-in for the two AutoModel hooks the keep policy calls, so they also run in an image without it.
The gradient tests need a GPU, the Wan block tests diffusers too, and the fused FFN-down and FP8 cases Primus-Turbo.
"""

import copy
import math
import operator
import re
import types

import pytest

torch = pytest.importorskip("torch")
try:
    from nemo_automodel.components.distributed import (
        activation_checkpointing as helpers,
    )
except ImportError:
    helpers = None

import torch._inductor.config as inductor_config  # noqa: E402
from torch import nn  # noqa: E402

from primus.backends.automodel.distributed import (  # noqa: E402
    activation_checkpointing as ac,
)

requires_automodel = pytest.mark.skipif(helpers is None, reason="AutoModel is not installed")
# What apply_keeping_self_attention takes from AutoModel: two hooks that add profiler and FSDP ops to SAC's ignore
# list. Neither kind of op runs in these tests, so without AutoModel a stand-in does.
KEEP_HELPERS = (
    helpers
    if helpers is not None
    else types.SimpleNamespace(
        ensure_profiler_ops_sac_ignored=lambda: None, ensure_fsdp_ops_sac_ignored=lambda: None
    )
)

KEPT_OPS = ("primus_ac_reuse_test::two_output_linear.default",)  # torch's name form, as Turbo exports
SAFE = ("primus_ac_reuse_test::two_output_linear",)
# What a canary that stops failing means, for its assertion message.
CANARY_PASSED = (
    "If this torch has https://github.com/pytorch/pytorch/pull/201974 (selective checkpointing copies the outputs it "
    "caches), that is expected of every canary in this file, and the keep-safe compile can go. If not, find a block "
    "that still triggers the overwrite"
)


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


def _keep_safe(model):
    """Per wrapped block: whether its module compiles with the keep-safe options."""
    return ["compile" in vars(getattr(block, "_checkpoint_wrapped_module", block)) for block in model.blocks]


def test_a_kept_op_not_declared_safe_compiles_the_wrapped_blocks_without_reuse(reuse_on, monkeypatch):
    """Fails closed: a kept op nobody declared safe is protected."""
    model = _Model()
    ac.apply_keeping_self_attention(KEEP_HELPERS, model, ("blocks",), log_prefix="[test]", extra_ops=KEPT_OPS)
    # the process-wide config is left alone
    assert inductor_config.inplace_buffers and inductor_config.allow_buffer_reuse
    assert _keep_safe(model) == [True, True]
    inner = model.blocks[0]._checkpoint_wrapped_module
    assert _compile_options(monkeypatch, inner)["options"] == ac.KEEP_SAFE_INDUCTOR_OPTIONS


@pytest.mark.parametrize("extra_ops", [(), KEPT_OPS], ids=["attention_only", "declared_safe"])
def test_keeps_declared_safe_leave_inductor_alone(reuse_on, monkeypatch, extra_ops):
    """Self-attention outputs, and kept ops declared safe (their outputs the backward saves, or the block
    returns), compile with Inductor's settings."""
    model = _Model()
    ac.apply_keeping_self_attention(
        KEEP_HELPERS, model, ("blocks",), log_prefix="[test]", extra_ops=extra_ops, reuse_safe_ops=SAFE
    )
    assert _keep_safe(model) == [False, False]
    for block in model.blocks:
        assert "options" not in _compile_options(monkeypatch, block._checkpoint_wrapped_module)


def test_only_the_wrapped_blocks_compile_keep_safe():
    """With ``wrap_blocks``, the blocks left unwrapped keep Inductor's settings."""
    model = _Model()
    ac.apply_keeping_self_attention(
        KEEP_HELPERS, model, ("blocks",), log_prefix="[test]", extra_ops=KEPT_OPS, wrap_blocks=1
    )
    assert _keep_safe(model) == [True, False]
    assert not hasattr(model.blocks[1], "_checkpoint_wrapped_module")


def test_one_undeclared_kept_op_is_enough():
    model = _Model()
    ac.apply_keeping_self_attention(
        KEEP_HELPERS,
        model,
        ("blocks",),
        log_prefix="[test]",
        extra_ops=KEPT_OPS + ("aten::mm",),
        reuse_safe_ops=SAFE,
    )
    assert _keep_safe(model) == [True, True]


def test_safe_declarations_match_by_op_in_either_name_form():
    """A declaration names an op (no overload); it matches the kept op in torch's or the ``torch.ops`` form, and a
    declaration for an op that is not kept changes nothing."""
    for kept, safe in (
        (KEPT_OPS, ("primus_ac_reuse_test.two_output_linear",)),
        (("primus_ac_reuse_test.two_output_linear.default",), SAFE),
    ):
        model = _Model()
        ac.apply_keeping_self_attention(
            KEEP_HELPERS, model, ("blocks",), log_prefix="[test]", extra_ops=kept, reuse_safe_ops=safe
        )
        assert _keep_safe(model) == [False, False]
    model = _Model()
    ac.apply_keeping_self_attention(
        KEEP_HELPERS, model, ("blocks",), log_prefix="[test]", reuse_safe_ops=SAFE + ("aten::mm",)
    )
    assert _keep_safe(model) == [False, False]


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


def test_another_backend_gets_no_options_and_a_warning_once(monkeypatch, caplog):
    """Only the string ``"inductor"`` gets the options; anything else (a callable that may run Inductor itself
    included) is compiled as asked, with one warning per process."""
    monkeypatch.setattr(ac, "_keep_safe_backend_warned", False)
    module = nn.Linear(4, 4)
    ac.compile_keeping_outputs_intact(module)
    seen = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: seen.append(kw) or fn)

    def my_backend(gm, example_inputs):
        return gm

    with caplog.at_level("WARNING", logger=ac.__name__):
        module.compile(backend=my_backend)
        module.compile(backend="aot_eager")
    assert seen == [{"backend": my_backend}, {"backend": "aot_eager"}]
    warned = [r for r in caplog.records if "added only for backend='inductor'" in r.getMessage()]
    assert len(warned) == 1 and "my_backend" in warned[0].getMessage()


def test_keep_safe_compile_survives_pickling(monkeypatch):
    """A whole-model ``torch.save`` / ``torch.load`` (or a pickle round trip) keeps the instance compile, bound to
    the loaded module."""
    import io
    import pickle

    module = nn.Linear(4, 4)
    ac.compile_keeping_outputs_intact(module)
    buffer = io.BytesIO()
    torch.save(module, buffer)
    buffer.seek(0)
    for loaded in (torch.load(buffer, weights_only=False), pickle.loads(pickle.dumps(module))):
        compiled = []
        monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append((fn, kw)) or fn)
        loaded.compile()
        ((fn, kwargs),) = compiled
        assert fn.__self__ is loaded
        assert kwargs["options"] == ac.KEEP_SAFE_INDUCTOR_OPTIONS
        torch.testing.assert_close(loaded.weight, module.weight)


def test_a_routed_linear_survives_pickling_and_a_deep_copy():
    """``kept_linear.route`` replaces the linear's ``forward`` on the instance: a loaded or copied linear keeps the
    kept op and computes with its own weight, not the original's."""
    import io
    import pickle

    from primus.backends.automodel.models.wan import kept_linear

    module = nn.Linear(4, 6)
    assert kept_linear.route(module)
    buffer = io.BytesIO()
    torch.save(module, buffer)
    buffer.seek(0)
    x = torch.randn(3, 4)
    want = module(x)
    clones = (
        torch.load(buffer, weights_only=False),
        pickle.loads(pickle.dumps(module)),
        copy.deepcopy(module),
    )
    for clone in clones:
        assert clone.forward.func is kept_linear._kept_forward
        torch.testing.assert_close(clone(x), want)
        with torch.no_grad():
            clone.weight.zero_()
            clone.bias.zero_()
        assert torch.count_nonzero(clone(x)) == 0
        torch.testing.assert_close(module(x), want)


def test_keep_safe_compile_survives_a_deep_copy(monkeypatch):
    """The instance compile is a partial over the module, so a deep copy (an EMA or eval copy) compiles itself, not
    the original, with the keep-safe options."""
    module = nn.Linear(4, 4)
    ac.compile_keeping_outputs_intact(module)
    clone = copy.deepcopy(module)
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append((fn, kw)) or fn)
    clone.compile()
    ((fn, kwargs),) = compiled
    assert fn.__self__ is clone
    assert kwargs["options"] == ac.KEEP_SAFE_INDUCTOR_OPTIONS


@pytest.mark.parametrize("declared", [False, True], ids=["undeclared", "declared_safe"])
def test_automodels_per_layer_compile_passes_the_keep_safe_options(monkeypatch, caplog, declared):
    """AutoModel's per-layer compile (``_apply_per_layer_compile``, run after sharding when compile is on) unwraps
    each plain checkpoint wrapper and calls ``compile()`` on the block inside: with an undeclared kept op the
    keep-safe options reach torch.compile for every block and the hook logs once; with every kept op declared safe,
    no options and no line. torch.compile is mocked, nothing compiles."""
    parallelizer = pytest.importorskip("nemo_automodel.components.distributed.parallelizer")
    # leaves DTensor alone
    monkeypatch.setattr(parallelizer, "_patch_dtensor_spec_hash_for_symint", lambda: None)
    monkeypatch.setattr(ac, "_keep_safe_compile_logged", False)
    model = _Model()
    ac.apply_keeping_self_attention(
        KEEP_HELPERS,
        model,
        ("blocks",),
        log_prefix="[test]",
        extra_ops=KEPT_OPS,
        reuse_safe_ops=SAFE if declared else (),
    )
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append((fn, kw)) or fn)
    with caplog.at_level("INFO", logger=ac.__name__):
        parallelizer._apply_per_layer_compile(model)
    assert [fn.__self__ for fn, _ in compiled] == [block._checkpoint_wrapped_module for block in model.blocks]
    for _, kwargs in compiled:
        assert kwargs.get("options") == (None if declared else ac.KEEP_SAFE_INDUCTOR_OPTIONS)
    logged = [r for r in caplog.records if "logged once" in r.getMessage()]
    assert len(logged) == (0 if declared else 1)


@requires_automodel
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
                KEEP_HELPERS,
                model,
                ("blocks",),
                log_prefix="[test]",
                extra_ops=KEPT_OPS,  # not declared safe: the blocks compile keep-safe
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
        "canary: without the fix the gradients are right too, so the kept output is no longer overwritten in this "
        f"block. {CANARY_PASSED}"
    )


class _WanBlocks(nn.Module):
    """Diffusers Wan blocks under ``blocks``, with the fused self-attention QKV (``attn1.to_qkv``) and the QK
    RMSNorm across heads, as the Wan models train."""

    def __init__(self, dim, ffn_dim, heads, count):
        super().__init__()
        from diffusers.models.transformers.transformer_wan import WanTransformerBlock

        self.blocks = nn.ModuleList(
            WanTransformerBlock(
                dim=dim,
                ffn_dim=ffn_dim,
                num_heads=heads,
                qk_norm="rms_norm_across_heads",
                cross_attn_norm=True,
            )
            for _ in range(count)
        )
        for block in self.blocks:
            block.attn1.fuse_projections()

    def forward(self, hidden, enc, temb, rot):
        for block in self.blocks:
            hidden = block(hidden, enc, temb, rot)
        return hidden


def _biasless_up(block):
    """Route the FFN up-projection through a kept op without its bias, the bias added outside: the pattern
    Inductor overwrote (a bias add + GELU fused in place into the kept output). Not declared safe."""
    proj = block.ffn.net[0].proj

    def forward(x):
        out = torch.ops.primus_ac_reuse_test.two_output_linear(x.reshape(-1, x.shape[-1]), proj.weight)[0]
        return out.reshape(*x.shape[:-1], -1) + proj.bias

    proj.forward = forward


def _same_grads(got, want):
    """Bit-identical gradients; a parameter the blocks do not use (the unfused Q/K/V) has none on both sides."""
    return all(
        (g is None and w is None) or (g is not None and w is not None and torch.equal(g, w))
        for g, w in zip(got, want)
    )


def _deviation(got, want):
    """The largest relative difference between paired gradients: the norm of the difference over the norm of the
    reference, per gradient."""
    worst = 0.0
    for g, w in zip(got, want):
        if g is None or w is None:
            if g is not None or w is not None:
                return math.inf
            continue
        g, w = g.float(), w.float()
        worst = max(worst, ((g - w).norm() / w.norm().clamp_min(torch.finfo(torch.float32).tiny)).item())
    return worst


# Every element of a bf16 gradient one unit in the last place off moves it by at most this, relative to its norm.
# The canary must deviate by well more: rounding differences between two compiles stay far below it.
BF16_LAST_BIT = 2.0**-7


def _view_base(node):
    """The graph value ``node`` is a view of (``node`` itself when it is not a view)."""
    while node.op == "call_function":
        source = node.args[0] if node.target is operator.getitem else node
        if not getattr(source.target, "is_view", False):  # an OpOverload that returns a view of its input
            break
        node = source.args[0]
    return node


def _kept_outputs_leaving(graph, names):
    """Per call, in a graph Inductor compiles, of an op in ``names`` (``(namespace, name)``): whether each of its
    tensor outputs leaves the graph, as an output or a view of one. For a forward graph the outputs are what the
    block returns and what its backward saves; a buffer that leaves the graph is not one Inductor can write a later
    kernel into or hand to a later allocation, so a kept output that leaves is safe from both reuses."""
    output = next(node for node in graph.nodes if node.op == "output")
    leaving = set()
    torch.fx.node.map_arg(output.args, lambda node: leaving.add(_view_base(node)))
    calls = []
    for node in graph.nodes:
        if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
            continue
        if ac._op_name(node.target.name()) not in names:
            continue
        returns = node.target._schema.returns
        if len(returns) == 1:
            values = [node]
        else:  # a tuple: its outputs are the getitems, and one nothing reads has none
            by_index = {user.args[1]: user for user in node.users if user.target is operator.getitem}
            values = [
                by_index.get(i) for i, r in enumerate(returns) if isinstance(r.type, torch._C.TensorType)
            ]
        calls.append((node.target.name(), [value in leaving for value in values]))
    return calls


def _is_attention_forward(func):
    """An op named like an attention forward, listed by the keep policy or not."""
    name = str(func)
    return bool(re.search("attn|attention", name)) and not re.search("backward|bwd", name)


def _record_attention_decisions(monkeypatch):
    """Record what the keep policy decides for each attention forward in the forward pass, as ``(is self-attention,
    decision)``, by wrapping the policy ``make_keep_self_attention_context_fn`` hands to SAC. Returns the list it
    appends to."""
    import torch.utils.checkpoint as checkpoint

    calls = []
    stock = checkpoint.create_selective_checkpoint_contexts

    def contexts(policy_fn, *args, **kwargs):
        def policy(ctx, func, *op_args, **op_kwargs):
            decision = policy_fn(ctx, func, *op_args, **op_kwargs)
            if not ctx.is_recompute and _is_attention_forward(func):
                calls.append((ac.is_self_attention(op_args), decision))
            return decision

        return stock(policy, *args, **kwargs)

    monkeypatch.setattr(checkpoint, "create_selective_checkpoint_contexts", contexts)
    return calls


def _attention_runs_mode():
    """A dispatch mode that counts the self-attention forwards that run while it is active. Around the backward it
    counts the recompute's: an output SAC hands back from its cache does not run. The compiler ignores it, as it
    ignores SAC's own modes."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class AttentionRuns(TorchDispatchMode):
        @classmethod
        def ignore_compile_internals(cls):
            return True

        def __init__(self):
            super().__init__()
            self.self_attention = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if _is_attention_forward(func) and ac.is_self_attention(args):
                self.self_attention += 1
            return func(*args, **(kwargs or {}))

    return AttentionRuns()


# Kept ops, as the Wan parallelizer routes them, on top of the self-attention the policy always keeps.
KEPT_CASES = [
    "attention",
    "kept_linear",
    "ffn_down_fused",
    "kept_linear+ffn_down_fused",
    "undeclared_biasless_up",
]
# (dim, ffn_dim, heads, blocks): two narrow blocks, and one block at a Wan model's width for the declared-safe keeps,
# since Inductor's reuse decisions depend on the shapes
NARROW, WIDE = (128, 512, 2, 2), (1536, 8960, 12, 1)
WAN_CASES = [(kept, NARROW) for kept in KEPT_CASES] + [
    (kept, WIDE) for kept in KEPT_CASES if kept != "undeclared_biasless_up"
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("kept,shape", WAN_CASES, ids=[f"{k}-{s[0]}x{s[2]}" for k, s in WAN_CASES])
def test_a_wan_block_with_reuse_on_hands_back_the_kept_outputs(monkeypatch, kept, shape):
    """Backs each ``REUSE_SAFE_OPS`` declaration: inner-compiled Wan blocks under the keep policy, with Inductor's
    in-place and buffer reuse on, give gradients bit-identical to the same blocks compiled without checkpointing,
    in as many graphs, and the routed linears and the self-attention forward run once per step (the policy keeps
    self-attention; the gradients would match without it). Declared-safe keeps compile with Inductor's
    settings, and every output of a kept op leaves the compiled forward (returned, or saved for the backward),
    which is what the declaration claims and holds at any shape. An undeclared kept op makes the blocks compile
    keep-safe (its reference compiles with the same options, which change Inductor's code enough to move a last
    bit); its kept output stays inside the compiled forward, and its canary, the same blocks without the fix,
    deviates from blocks compiled with the same options without checkpointing by well more than rounding, so this
    block does get its kept output overwritten."""
    pytest.importorskip("diffusers")
    import torch._functorch.config as functorch_config
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    from torch._dynamo.utils import counters

    from primus.backends.automodel.models.wan import ffn_down_fused, kept_linear

    monkeypatch.setattr(inductor_config, "inplace_buffers", True)
    monkeypatch.setattr(inductor_config, "allow_buffer_reuse", True)
    monkeypatch.setattr(WanTransformerBlock, "forward", WanTransformerBlock.forward)
    monkeypatch.setattr(ffn_down_fused, "_state", {"in_use": False, "op": None})
    if "ffn_down_fused" in kept:
        try:
            import primus_turbo.pytorch.ops as turbo_ops
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"Primus-Turbo does not import here: {exc}")
        if not hasattr(turbo_ops, "ffn_down_gated_residual"):
            pytest.skip("the installed Primus-Turbo predates ffn_down_gated_residual")
        assert ffn_down_fused.ensure() is True
    linear_calls = {"n": 0}
    stock_linear = kept_linear._linear

    def counted_linear(*args):
        linear_calls["n"] += 1
        return stock_linear(*args)

    monkeypatch.setattr(kept_linear, "_linear", counted_linear)
    extra_ops, safe = (), ()
    if "kept_linear" in kept:
        extra_ops, safe = ("primus_automodel::kept_linear.default",), kept_linear.REUSE_SAFE_OPS
    if "ffn_down_fused" in kept:
        extra_ops, safe = extra_ops + ffn_down_fused.KEPT_OPS, safe + ffn_down_fused.REUSE_SAFE_OPS
    if kept == "undeclared_biasless_up":
        extra_ops = KEPT_OPS
    # every compiled graph goes through the check of the kept outputs; no cached graph skips it
    names, seen = {ac._op_name(op) for op in extra_ops}, []
    monkeypatch.setattr(inductor_config, "fx_graph_cache", False)
    monkeypatch.setattr(functorch_config, "enable_autograd_cache", False, raising=False)
    monkeypatch.setattr(
        inductor_config,
        "post_grad_custom_post_pass",
        lambda graph: seen.extend(_kept_outputs_leaving(graph, names)),
    )
    attention = _record_attention_decisions(monkeypatch)

    dim, _, heads, count = shape
    torch.manual_seed(0)
    reference = _WanBlocks(*shape).to("cuda", torch.bfloat16)
    B, S, T = 2, 256, 32
    gen = torch.Generator(device="cuda").manual_seed(1)
    hidden, enc, temb = (
        torch.randn(size, generator=gen, device="cuda").to(torch.bfloat16)
        for size in ((B, S, dim), (B, T, dim), (B, 6, dim))
    )
    rot = tuple(torch.randn((1, S, 1, dim // heads), generator=gen, device="cuda") for _ in range(2))

    def run(checkpointed, keep_safe=True):
        """``keep_safe=False`` compiles every block with Inductor's options, as the canary (checkpointed) and its
        reference (not checkpointed)."""
        torch._dynamo.reset()
        counters.clear()
        seen.clear()
        attention.clear()
        model = _WanBlocks(*shape).to("cuda", torch.bfloat16)
        model.load_state_dict(reference.state_dict())
        if "kept_linear" in kept:
            assert kept_linear.install(model, ffn_up=True, qkv=True, log_prefix="[test]") == 2 * count
            # what the Wan parallelizer passes: plain linears call the BF16 kept op only
            assert kept_linear.routed_ops(model) == extra_ops[:1]
        if kept == "undeclared_biasless_up":
            for block in model.blocks:
                _biasless_up(block)
        if checkpointed:
            ac.apply_keeping_self_attention(
                KEEP_HELPERS,
                model,
                ("blocks",),
                log_prefix="[test]",
                extra_ops=extra_ops,
                reuse_safe_ops=safe,
            )
        elif kept == "undeclared_biasless_up" and keep_safe:
            # the reference compiles with the keep-safe options too
            for block in model.blocks:
                ac.compile_keeping_outputs_intact(block)
        compiled_keep_safe = _keep_safe(model)
        for block in model.blocks:
            inner = getattr(block, "_checkpoint_wrapped_module", block)
            # as AutoModel's per-layer compile does for plain wrappers; keep_safe=False skips the instance compile
            (inner.compile if keep_safe else type(inner).compile.__get__(inner))()
        linear_calls["n"] = 0
        h, e, t = (v.clone().requires_grad_(True) for v in (hidden, enc, temb))
        for p in model.parameters():
            p.grad = None
        loss = model(h, e, t, rot).float().square().sum()
        with _attention_runs_mode() as recomputed:
            loss.backward()
        grads = [h.grad, e.grad, t.grad] + [p.grad for p in model.parameters()]
        stats = (counters["stats"]["unique_graphs"], sum(counters["graph_break"].values()), linear_calls["n"])
        return grads, stats, compiled_keep_safe, list(seen), (list(attention), recomputed.self_attention)

    canary_deviation = None
    try:
        want, want_stats, _, _, _ = run(False)
        again = run(False)[0]
        got, got_stats, keep_safe, kept_calls, attention_calls = run(True)
        if kept == "undeclared_biasless_up":
            plain = run(False, keep_safe=False)[0]
            try:
                canary_deviation = _deviation(run(True, keep_safe=False)[0], plain)
            except RuntimeError as e:  # an extern kernel's write trips SAC's mutation check
                if "has been mutated" not in str(e):
                    raise
                canary_deviation = math.inf
    finally:
        torch._dynamo.reset()
    assert _same_grads(again, want), "the reference is not deterministic"
    assert _same_grads(got, want)
    assert got_stats == want_stats, "(graphs, graph breaks, routed-linear calls) differ from no checkpointing"
    # The gradients match whether or not the policy keeps self-attention, so check that it does: an attention
    # forward the policy does not list would be recomputed, and every other check above would still pass.
    decisions, recomputed = attention_calls
    assert (
        sum(1 for is_self, _ in decisions if is_self) == count
    ), f"expected one self-attention forward per block in the forward; the policy saw {decisions}"
    assert recomputed == 0, (
        f"the self-attention forward ran {recomputed} more times in the recompute, so the keep policy does not keep "
        f"it (its decisions in the forward: {decisions})"
    )
    if extra_ops:
        assert kept_calls, "no kept op in the compiled graphs, so the check of their outputs saw nothing"
    if kept == "undeclared_biasless_up":
        assert keep_safe == [True] * count
        # Output 0 only: nothing reads the scale, so it never leaves and would satisfy the check by itself.
        assert not any(leaving[0] for _, leaving in kept_calls), (
            "the undeclared kept op's output leaves the compiled forward here, so this block no longer shows the "
            f"check catching an exposed output: {kept_calls}"
        )
        assert canary_deviation > 4 * BF16_LAST_BIT, (
            f"canary: without the fix this Wan block's gradients deviate by {canary_deviation:.3g} relative, not "
            f"well above rounding, so the kept output is no longer overwritten here. {CANARY_PASSED}"
        )
    else:
        assert keep_safe == [False] * count, "declared-safe keeps must compile with Inductor's settings"
        assert all(
            all(leaving) for _, leaving in kept_calls
        ), f"a declared-safe kept op's output stays inside the compiled forward: {kept_calls}"


FP8_CASES = [(delayed, shape) for shape in (NARROW, WIDE) for delayed in (False, True)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "delayed,shape", FP8_CASES, ids=[f"{'delayed' if d else 'dynamic'}-{s[0]}x{s[2]}" for d, s in FP8_CASES]
)
def test_a_wan_block_with_reuse_on_hands_back_the_kept_fp8_outputs(monkeypatch, delayed, shape):
    """Backs the FP8 ops' ``REUSE_SAFE_OPS`` declarations: Wan blocks whose FFN up-projection and fused QKV are
    traceable FP8 linears routed to the kept FP8 ops, inner-compiled under the keep policy with Inductor's in-place
    and buffer reuse on, compile with Inductor's settings and give gradients, and with delayed scaling stored scales,
    bit-identical to the same routed blocks compiled without checkpointing, over refresh and scaled steps, in as
    many graphs, with each kept op and the self-attention forward run once per step (a refresh forward of a
    delayed linear runs the unrouted linear, which is not kept). A kept output or a stored scale that Inductor
    overwrote would show in the gradients or in the scales the next steps cast with. As for the BF16 kept linear,
    narrow and at a Wan model's width, and every output of a kept FP8 op leaves the compiled forward, which is what
    the declarations claim and holds at any shape."""
    pytest.importorskip("diffusers")
    try:
        from primus_turbo.pytorch.core.low_precision import Format
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Primus-Turbo does not import here: {exc}")
    import torch._functorch.config as functorch_config
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    from torch._dynamo.utils import counters

    from primus.backends.automodel.models.wan import kept_linear
    from primus.backends.automodel.quantization import _fp8_delayed_scaling
    from primus.backends.automodel.quantization._fp8_linear_traceable import (
        SCALE_BUFFERS,
        TraceableFloat8Linear,
    )

    monkeypatch.setattr(inductor_config, "inplace_buffers", True)
    monkeypatch.setattr(inductor_config, "allow_buffer_reuse", True)
    monkeypatch.setattr(WanTransformerBlock, "forward", WanTransformerBlock.forward)
    state = {"step": 0, "refresh": True}
    monkeypatch.setattr(_fp8_delayed_scaling, "DELAYED_SCALE_STATE", state)
    gemms = {"n": 0}
    stock_gemm = kept_linear._fp8_gemm

    def counted_gemm(*args):
        gemms["n"] += 1
        return stock_gemm(*args)

    monkeypatch.setattr(kept_linear, "_fp8_gemm", counted_gemm)
    # every compiled graph goes through the check of the kept outputs; no cached graph skips it
    names, seen = {ac._op_name(op) for op in kept_linear.KEPT_LINEAR_OPS}, []
    monkeypatch.setattr(inductor_config, "fx_graph_cache", False)
    monkeypatch.setattr(functorch_config, "enable_autograd_cache", False, raising=False)
    monkeypatch.setattr(
        inductor_config,
        "post_grad_custom_post_pass",
        lambda graph: seen.extend(_kept_outputs_leaving(graph, names)),
    )
    attention = _record_attention_decisions(monkeypatch)

    def fp8(linear):
        """The production FP8 linear, traceable with delayed scaling, with ``linear``'s weights."""
        out = TraceableFloat8Linear(
            linear.in_features,
            linear.out_features,
            fp8_format=Format.HYBRID,
            dgrad_nt=True,
            delayed_scaling=delayed,
            inductor_cast=delayed,
            device="cuda",
            dtype=torch.bfloat16,
        )
        with torch.no_grad():
            out.weight.copy_(linear.weight)
            out.bias.copy_(linear.bias)
        return out

    dim, _, heads, count = shape
    torch.manual_seed(0)
    reference = _WanBlocks(*shape).to("cuda", torch.bfloat16)
    B, S, T = 2, 256, 32
    gen = torch.Generator(device="cuda").manual_seed(1)
    hidden, enc, temb = (
        torch.randn(size, generator=gen, device="cuda").to(torch.bfloat16)
        for size in ((B, S, dim), (B, T, dim), (B, 6, dim))
    )
    rot = tuple(torch.randn((1, S, 1, dim // heads), generator=gen, device="cuda") for _ in range(2))
    steps = (True, False, False, True) if delayed else (True,)

    def run(checkpointed):
        torch._dynamo.reset()
        counters.clear()
        seen.clear()
        attention.clear()
        model = _WanBlocks(*shape).to("cuda", torch.bfloat16)
        model.load_state_dict(reference.state_dict())
        for block in model.blocks:
            block.ffn.net[0].proj = fp8(block.ffn.net[0].proj)
            block.attn1.to_qkv = fp8(block.attn1.to_qkv)
        assert kept_linear.install(model, ffn_up=True, qkv=True, log_prefix="[test]") == 2 * count
        if checkpointed:
            ac.apply_keeping_self_attention(
                KEEP_HELPERS,
                model,
                ("blocks",),
                log_prefix="[test]",
                extra_ops=kept_linear.routed_ops(model),
                reuse_safe_ops=kept_linear.REUSE_SAFE_OPS,
            )
        assert (
            _keep_safe(model) == [False] * count
        ), "declared-safe keeps must compile with Inductor's settings"
        for block in model.blocks:
            getattr(block, "_checkpoint_wrapped_module", block).compile()
        per_step, recomputed = [], 0
        for step, refresh in enumerate(steps):
            state["refresh"] = refresh
            gemms["n"] = 0
            scale = 1.0 + 0.25 * step  # moves the amaxes, so a stale or wrong stored scale changes the casts
            h, e, t = (v.clone().mul_(scale).requires_grad_(True) for v in (hidden, enc, temb))
            model.zero_grad(set_to_none=True)
            loss = model(h, e, t, rot).float().square().sum()
            with _attention_runs_mode() as runs:
                loss.backward()
            recomputed += runs.self_attention
            grads = [h.grad, e.grad, t.grad] + [p.grad for p in model.parameters()]
            scales = [
                getattr(m, n).item()
                for m in model.modules()
                if isinstance(m, TraceableFloat8Linear) and delayed
                for n in SCALE_BUFFERS
            ]
            per_step.append((grads, scales, gemms["n"]))
        stats = (counters["stats"]["unique_graphs"], sum(counters["graph_break"].values()))
        return per_step, stats, list(seen), (list(attention), recomputed)

    try:
        want, want_stats, _, _ = run(False)
        again = run(False)[0]
        got, got_stats, kept_calls, attention_calls = run(True)
    finally:
        torch._dynamo.reset()
    for step, ((g, s, n), (a, _, _), (w, ws, wn)) in enumerate(zip(got, again, want)):
        assert _same_grads(a, w), f"step {step}: the reference is not deterministic"
        assert _same_grads(
            g, w
        ), f"step {step}: gradients differ from the blocks compiled without checkpointing"
        assert s == ws, f"step {step}: stored scales differ"
        # Each routed linear's kept op runs once; a delayed linear's refresh forward runs the unrouted linear.
        assert (
            n == wn == (0 if delayed and steps[step] else 2 * count)
        ), f"step {step}: kept FP8 GEMMs {n} (reference {wn})"
    assert got_stats == want_stats, "(graphs, graph breaks) differ from no checkpointing"
    decisions, recomputed = attention_calls
    assert (
        sum(1 for is_self, _ in decisions if is_self) == len(steps) * count
    ), f"expected one self-attention forward per block per step in the forward; the policy saw {decisions}"
    assert recomputed == 0, (
        f"the self-attention forward ran {recomputed} more times in the recompute, so the keep policy does not keep "
        f"it (its decisions in the forward: {decisions})"
    )
    assert kept_calls, "no kept FP8 op in the compiled graphs, so the check of their outputs saw nothing"
    assert all(
        all(leaving) for _, leaving in kept_calls
    ), f"a kept FP8 op's output stays inside the compiled forward: {kept_calls}"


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
