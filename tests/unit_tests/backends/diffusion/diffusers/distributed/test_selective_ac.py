###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Selective activation checkpointing (keep self-attention / FFN-up outputs): options, policy, gradients, saved-tensor
accounting, the real parser + finalize path (CPU, tiny Wan-like block)."""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)

F = torch.nn.functional
SEC = "primus_diffusion_parallel"


class Block(torch.nn.Module):
    """Wan-like: self-attention (SDPA), cross-attention (other key length), FFN with a GELU-wrapped up-projection."""

    def __init__(self, dim=16, heads=2):
        super().__init__()
        self.heads = heads
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.cq = torch.nn.Linear(dim, dim)
        self.ckv = torch.nn.Linear(dim, 2 * dim)
        self.out = torch.nn.Linear(dim, dim)
        self.up = torch.nn.Linear(dim, 2 * dim)
        self.down = torch.nn.Linear(2 * dim, dim)
        self.calls = {"attn": 0, "up": 0}

    def _split(self, t):
        b, s, d = t.shape
        return t.view(b, s, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, ctx):
        q, k, v = self.qkv(x).chunk(3, -1)
        self.calls["attn"] += 1
        a = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v))
        x = x + self.out(a.transpose(1, 2).reshape(x.shape))
        ck, cv = self.ckv(ctx).chunk(2, -1)
        c = F.scaled_dot_product_attention(self._split(self.cq(x)), self._split(ck), self._split(cv))
        x = x + c.transpose(1, 2).reshape(x.shape)
        self.calls["up"] += 1
        return x + self.down(F.gelu(self.up(x), approximate="tanh"))


class Toy(torch.nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block() for _ in range(n))

    def forward(self, x, ctx):
        for b in self.blocks:
            x = b(x, ctx)
        return x

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def activation_checkpoint_units(self):
        return list(self.blocks)

    def ac_ffn_up_linears(self):
        return [b.up for b in self.blocks]


@pytest.fixture
def opts(fresh_options):
    def setter(**kw):
        options.load({SEC: dict(kw)})

    return setter


def toy(seed=0):
    torch.manual_seed(seed)
    return Toy()


def data():
    torch.manual_seed(1)
    return torch.randn(2, 8, 16), torch.randn(2, 5, 16)


def grads(model):
    x, ctx = data()
    x.requires_grad_(True)
    model(x, ctx).square().sum().backward()
    return [x.grad] + [p.grad.clone() for p in model.parameters()]


def build(opts, **kw):
    opts(**kw)
    return fsdp.apply_activation_checkpointing(toy())


def counts(model):
    return [
        dict(b.calls) if hasattr(b, "calls") else dict(b._checkpoint_wrapped_module.calls)
        for b in model.blocks
    ]


# ---- options ---------------------------------------------------------------------------------------------


def test_options_are_declared_and_validate(fresh_options):
    options.load(
        {
            SEC: {
                "activation_checkpointing": True,
                "keep_self_attention_outputs": True,
                "keep_ffn_up_outputs": True,
            }
        }
    )
    options.validate()
    assert selective_ac.keep_options() == (True, True)


def test_defaults_are_off(fresh_options):
    options.load({SEC: {"activation_checkpointing": True}})
    assert selective_ac.keep_options() == (False, False)


def test_misspelled_option_fails_validation(fresh_options):
    options.load({SEC: {"keep_self_attention_output": True}})
    with pytest.raises(ValueError, match="keep_self_attention_output"):
        options.validate()


def test_keep_without_ac_is_refused(fresh_options):
    options.load({SEC: {"keep_ffn_up_outputs": True}})
    with pytest.raises(ValueError, match="activation_checkpointing"):
        selective_ac.keep_options()


def test_non_boolean_value_is_refused(fresh_options):
    options.load({SEC: {"activation_checkpointing": True, "keep_self_attention_outputs": "maybe"}})
    with pytest.raises(ValueError, match="true or false"):
        selective_ac.keep_options()


def test_ffn_up_with_compile_is_allowed(fresh_options):
    """kept_linear is a custom op the policy sees under compile (the compile refusal is gone)."""
    options.load(
        {
            SEC: {"activation_checkpointing": True, "keep_ffn_up_outputs": True},
            "primus_diffusion_compile": {"enable": True},
        }
    )
    assert selective_ac.keep_options() == (False, True)


def test_attention_only_with_compile_is_allowed(fresh_options):
    options.load(
        {
            SEC: {"activation_checkpointing": True, "keep_self_attention_outputs": True},
            "primus_diffusion_compile": {"enable": True},
        }
    )
    assert selective_ac.keep_options() == (True, False)


def test_model_without_ffn_up_linears_is_refused(opts):
    class Bare(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

        def fsdp_wrap_units(self):
            return list(self.blocks)

        def activation_checkpoint_units(self):  # the units are listed before ``prepare`` (S1)
            return list(self.blocks)

    opts(activation_checkpointing=True, keep_ffn_up_outputs=True)
    with pytest.raises(ValueError, match="ac_ffn_up_linears"):
        fsdp.apply_activation_checkpointing(Bare())


# ---- policy: what is kept, what is recomputed -----------------------------------------------------------------


def test_default_off_is_plain_full_ac(opts):
    model = build(opts, activation_checkpointing=True)
    x, ctx = data()
    model(x, ctx).sum().backward()
    # full AC: forward + recompute for both ops
    assert counts(model) == [{"attn": 2, "up": 2}] * 2
    assert not any(getattr(b._checkpoint_wrapped_module.up, "_primus_ac_routed", False) for b in model.blocks)


def test_kept_outputs_skip_exactly_the_recomputed_dispatches(opts):
    """The python forward reruns in the recompute (the op is skipped by the dispatcher, not the call): count the
    attention kernel dispatches instead."""
    ran = []
    from torch.utils._python_dispatch import TorchDispatchMode

    class Rec(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ran.append(str(func))
            return func(*args, **(kwargs or {}))

    def attn_dispatches(**kw):
        ran.clear()
        model = build(opts, activation_checkpointing=True, **kw)
        x, ctx = data()
        x.requires_grad_(True)
        out = model(x, ctx)
        with Rec():
            out.sum().backward()
        return sum("scaled_dot_product" in r and "backward" not in r for r in ran), sum(
            "addmm" in r or r.startswith("aten.mm") for r in ran
        )

    full_attn, full_mm = attn_dispatches()
    keep_attn, keep_mm = attn_dispatches(keep_self_attention_outputs=True)
    both_attn, both_mm = attn_dispatches(keep_self_attention_outputs=True, keep_ffn_up_outputs=True)
    # 2 blocks x (self + cross) recomputed under full AC; keeping drops the 2 self-attention forwards
    assert full_attn - keep_attn == 2 and both_attn == keep_attn
    # FFN up: one addmm recompute saved per block (backward GEMMs are mm and unchanged)
    assert full_mm == keep_mm and full_mm - both_mm == 2


@pytest.mark.parametrize(
    "kw",
    [
        {"keep_self_attention_outputs": True},
        {"keep_ffn_up_outputs": True},
        {"keep_self_attention_outputs": True, "keep_ffn_up_outputs": True},
    ],
)
def test_gradients_match_full_ac_and_no_ac(opts, kw):
    reference = grads(toy())  # no AC
    full = grads(build(opts, activation_checkpointing=True))
    selective = grads(build(opts, activation_checkpointing=True, **kw))
    for r, f, s in zip(reference, full, selective):
        torch.testing.assert_close(f, r)  # full AC = no AC
        assert torch.equal(s, f)  # keeping an output is not approximating it: bitwise against full AC
        torch.testing.assert_close(s, r)


def test_cross_attention_shape_test():
    """Cross-attention (key length 5 != query 8) is not self-attention (the dispatch count test above shows it is
    recomputed)."""
    q, k = torch.zeros(1, 2, 8, 4), torch.zeros(1, 2, 5, 4)
    assert selective_ac.is_self_attention((q, q, q)) and not selective_ac.is_self_attention((q, k, k))


@pytest.fixture
def kept_ops(monkeypatch):
    """The ops the policy saves in a forward (not the recompute), recorded by wrapping the policy."""
    import torch.utils.checkpoint as ckpt

    kept = []
    real = ckpt.create_selective_checkpoint_contexts

    def spy(policy, *a, **k):
        def recording(ctx, func, *args, **kwargs):
            decision = policy(ctx, func, *args, **kwargs)
            if decision == ckpt.CheckpointPolicy.MUST_SAVE and not ctx.is_recompute:
                kept.append(str(func))
            return decision

        return real(recording, *a, **k)

    monkeypatch.setattr(ckpt, "create_selective_checkpoint_contexts", spy)
    return kept


def test_saved_tensor_accounting(opts, kept_ops):
    """What the policy keeps in the forward (not the recompute), per mode: op counts and bytes. Full AC keeps nothing
    but the block inputs; keeping adds one self-attention output (+ lse) and one up-projection output per block.
    """
    kept = kept_ops

    def run(**kw):
        kept.clear()
        model = build(opts, activation_checkpointing=True, **kw)
        x, ctx = data()
        x.requires_grad_(True)
        model(x, ctx).sum().backward()
        return list(kept)

    assert run() == []
    attn = run(keep_self_attention_outputs=True)
    assert len(attn) == 2 and all(
        "scaled_dot_product" in k for k in attn
    )  # one per block; cross-attention not kept
    up = run(keep_ffn_up_outputs=True)
    assert len(up) == 2 and all(
        "kept_linear" in k for k in up
    )  # only the routed up-projection, not qkv/out/down
    both = run(keep_self_attention_outputs=True, keep_ffn_up_outputs=True)
    assert sorted(both) == sorted(attn + up)


def test_policy_sees_query_and_key_of_a_custom_op_called_with_keywords(opts, kept_ops, monkeypatch):
    """Primus-Turbo calls its attention op as ``op(q=q, k=k, ...)``: the dispatcher hands the policy q and k
    positionally, so the self / cross test still works. A CPU custom op stands in for it."""

    @torch.library.custom_op("primus_test_sac::attn_fwd", mutates_args=())
    def attn_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v)

    @attn_fwd.register_fake
    def _(q, k, v):
        return torch.empty_like(q)

    class Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            ctx.save_for_backward(q, k, v)
            return torch.ops.primus_test_sac.attn_fwd(q=q, k=k, v=v)  # keyword call, as Turbo does

        @staticmethod
        def backward(ctx, g):
            q, k, v = (t.detach().requires_grad_() for t in ctx.saved_tensors)
            with torch.enable_grad():
                out = F.scaled_dot_product_attention(q, k, v)
                return torch.autograd.grad(out, (q, k, v), g)

    class KwBlock(Block):
        def forward(self, x, ctx):
            q, k, v = self.qkv(x).chunk(3, -1)
            self.calls["attn"] += 1
            x = x + self.out(
                Fn.apply(self._split(q), self._split(k), self._split(v)).transpose(1, 2).reshape(x.shape)
            )
            ck, cv = self.ckv(ctx).chunk(2, -1)
            c = Fn.apply(self._split(self.cq(x)), self._split(ck), self._split(cv))  # cross: other key length
            return x + c.transpose(1, 2).reshape(x.shape)

    monkeypatch.setattr(selective_ac, "ATTENTION_FORWARD_OPS", ("primus_test_sac.attn_fwd",))
    opts(activation_checkpointing=True, keep_self_attention_outputs=True)
    torch.manual_seed(0)
    model = Toy()
    model.blocks = torch.nn.ModuleList(KwBlock() for _ in range(2))
    model = fsdp.apply_activation_checkpointing(model)
    x, ctx = data()
    x.requires_grad_(True)
    model(x, ctx).sum().backward()
    assert len(kept_ops) == 2 and all("attn_fwd" in k for k in kept_ops)  # self-attention only, one per block


@pytest.mark.parametrize(
    "op_name", ["attention_aiter_forward_impl", "attention_triton_forward_impl"], ids=["flash", "fp8"]
)
def test_the_attention_forward_op_of_each_turbo_backend_is_kept(opts, kept_ops, op_name):
    """Primus-Turbo's bf16 flash attention forwards through ``primus_turbo::attention_aiter_forward_impl`` and its FP8
    attention through ``primus_turbo::attention_triton_forward_impl`` (``TritonFlashAttnFunc`` with ``use_fp8``): the
    default op list must name both, or ``keep_self_attention_outputs`` with ``attention.backend: fp8`` keeps nothing
    and recomputes the attention. A CPU stand-in custom op carries the real name (skipped where the real op exists).
    """
    if torch._C._dispatch_has_kernel(f"primus_turbo::{op_name}"):
        pytest.skip("the real Primus-Turbo op is registered here")
    lib = torch.library.Library("primus_turbo", "FRAGMENT")
    lib.define(f"{op_name}(Tensor q, Tensor k, Tensor v) -> Tensor")
    lib.impl(op_name, lambda q, k, v: F.scaled_dot_product_attention(q, k, v), "CompositeExplicitAutograd")

    try:
        op = getattr(torch.ops.primus_turbo, op_name)

        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v):
                ctx.save_for_backward(q, k, v)
                return op(q, k, v)

            @staticmethod
            def backward(ctx, g):
                q, k, v = (t.detach().requires_grad_() for t in ctx.saved_tensors)
                with torch.enable_grad():
                    return torch.autograd.grad(F.scaled_dot_product_attention(q, k, v), (q, k, v), g)

        class OpBlock(Block):
            def forward(self, x, ctx):
                q, k, v = self.qkv(x).chunk(3, -1)
                x = x + self.out(
                    Fn.apply(self._split(q), self._split(k), self._split(v)).transpose(1, 2).reshape(x.shape)
                )
                ck, cv = self.ckv(ctx).chunk(2, -1)
                c = Fn.apply(self._split(self.cq(x)), self._split(ck), self._split(cv))  # cross: other length
                return x + c.transpose(1, 2).reshape(x.shape)

        opts(activation_checkpointing=True, keep_self_attention_outputs=True)
        torch.manual_seed(0)
        model = Toy()
        model.blocks = torch.nn.ModuleList(OpBlock() for _ in range(2))
        model = fsdp.apply_activation_checkpointing(model)
        x, ctx = data()
        x.requires_grad_(True)
        model(x, ctx).sum().backward()
        assert len(kept_ops) == 2 and all(
            op_name in k for k in kept_ops
        )  # self-attention only, one per block
    finally:
        lib._destroy()


def test_first_backward_logs_how_many_outputs_were_kept(opts, monkeypatch):
    messages = []
    monkeypatch.setattr(selective_ac, "_log", messages.append)
    model = build(
        opts, activation_checkpointing=True, keep_self_attention_outputs=True, keep_ffn_up_outputs=True
    )
    x, ctx = data()
    x.requires_grad_(True)
    model(x, ctx).sum().backward()
    assert not any("first forward kept" in m for m in messages)  # reported when the next forward starts
    model(x, ctx).sum().backward()
    model(x, ctx).sum().backward()  # later steps: not logged again
    assert any("2 checkpointed block(s)" in m for m in messages)
    reports = [m for m in messages if "first forward kept" in m]
    assert len(reports) == 1 and "2 self-attention" in reports[0] and "2 FFN-up" in reports[0]


def _first_forward_warnings(monkeypatch, model):
    """Run two backward passes (the first forward is reported when the next forward starts) and return the warnings."""
    warnings = []
    monkeypatch.setattr(selective_ac, "_warn", warnings.append)
    x, ctx = data()
    x.requires_grad_(True)
    model(x, ctx).sum().backward()
    model(x, ctx).sum().backward()
    return warnings


def test_first_forward_report_is_quiet_when_every_block_kept_one_self_attention_output(opts, monkeypatch):
    model = build(opts, activation_checkpointing=True, keep_self_attention_outputs=True)
    assert _first_forward_warnings(monkeypatch, model) == []


def test_first_forward_report_warns_when_the_attention_count_is_wrong(opts, monkeypatch):
    """A block whose attention the policy does not see (here: no fused attention op at all, the scores are written out)
    keeps 0 outputs: the same report that warns about a wrong ``ffn_up`` / ``ffn_down`` / ``qkv`` count warns.
    """

    class PlainAttentionBlock(Block):
        def forward(self, x, ctx):
            q, k, v = (self._split(t) for t in self.qkv(x).chunk(3, -1))
            scores = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
            x = x + self.out((scores @ v).transpose(1, 2).reshape(x.shape))
            return x + self.down(F.gelu(self.up(x), approximate="tanh"))

    opts(activation_checkpointing=True, keep_self_attention_outputs=True)
    toy_model = toy()
    toy_model.blocks = torch.nn.ModuleList(PlainAttentionBlock() for _ in range(2))
    model = fsdp.apply_activation_checkpointing(toy_model)
    warnings = _first_forward_warnings(monkeypatch, model)
    assert len(warnings) == 1
    assert "expected at least 2 kept attention output(s) (one per checkpointed block)" in warnings[0]
    assert "first training forward kept 0" in warnings[0]


def test_first_forward_report_accepts_more_than_one_attention_output_per_block(opts, monkeypatch):
    """An attention that runs one SDPA call per sample (Mochi-1 loops over the batch) keeps one output per sample and
    block: not a miss."""

    class PerSampleAttentionBlock(Block):
        def forward(self, x, ctx):
            q, k, v = (self._split(t) for t in self.qkv(x).chunk(3, -1))
            outs = [
                F.scaled_dot_product_attention(q[i : i + 1], k[i : i + 1], v[i : i + 1]) for i in range(2)
            ]
            x = x + self.out(torch.cat(outs).transpose(1, 2).reshape(x.shape))
            return x + self.down(F.gelu(self.up(x), approximate="tanh"))

    opts(activation_checkpointing=True, keep_self_attention_outputs=True)
    toy_model = toy()
    toy_model.blocks = torch.nn.ModuleList(PerSampleAttentionBlock() for _ in range(2))
    assert _first_forward_warnings(monkeypatch, fsdp.apply_activation_checkpointing(toy_model)) == []


def test_first_forward_report_does_not_check_attention_when_it_is_not_kept(opts, monkeypatch):
    model = build(opts, activation_checkpointing=True, keep_ffn_up_outputs=True)
    assert [w for w in _first_forward_warnings(monkeypatch, model) if "attention" in w] == []


def test_op_lookup_is_cached(opts, monkeypatch):
    calls = []
    real = selective_ac.resolve_ops
    monkeypatch.setattr(selective_ac, "resolve_ops", lambda paths: calls.append(paths) or real(paths))
    model = build(
        opts, activation_checkpointing=True, keep_self_attention_outputs=True, keep_ffn_up_outputs=True
    )
    x, ctx = data()
    x.requires_grad_(True)
    model(x, ctx).sum().backward()
    model(x, ctx).sum().backward()
    assert len(calls) == 2  # attention + gemm sets, once, not once per block and step


def test_trainer_setup_refuses_keep_options_without_activation_checkpointing(fresh_options):
    """The AC hook never runs without activation_checkpointing, so setup (not the hook) has to refuse."""
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({SEC: {"keep_self_attention_outputs": True}})
    args = SimpleNamespace(sections={"parallelism": {}, "data": {}, "training": {}})
    with pytest.raises(ValueError, match="activation_checkpointing"):
        DiffusersTrainer._validate_run_options(args)


# ---- real parser + finalize ----------------------------------------------------------------------------------


def test_measurement_style_config_with_options_on_goes_through_parser_and_finalize(
    fresh_options, tmp_path, monkeypatch
):
    pytest.importorskip("yaml")
    from pathlib import Path

    from primus.core.config.primus_config import get_module_config, load_primus_config

    monkeypatch.setenv("PRIMUS_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "run"))
    root = Path(__file__).resolve().parents[6]
    path = (
        root / "examples/diffusion/configs/MI355X/wan2.1_t2v_14b_diffusers-synthetic-12480tok-pretrain.yaml"
    )
    params = get_module_config(load_primus_config(path), "pre_trainer").params
    section = params.primus_diffusion_parallel
    section = section if isinstance(section, dict) else vars(section)
    section["keep_self_attention_outputs"] = True
    section["keep_ffn_up_outputs"] = True
    from ..test_args import _validated

    args = _validated(params)
    assert args.model["name"] == "wan"
    assert selective_ac.keep_options() == (True, True)
    from primus.backends.diffusion.diffusers import components, models

    models.load_all()
    components.load_all()
    options.validate()  # both keys are declared


def test_measurement_example_default_leaves_the_options_off(fresh_options, tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    from pathlib import Path

    from primus.core.config.primus_config import get_module_config, load_primus_config

    monkeypatch.setenv("PRIMUS_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "run"))
    root = Path(__file__).resolve().parents[6]
    path = (
        root / "examples/diffusion/configs/MI355X/wan2.1_t2v_14b_diffusers-synthetic-12480tok-pretrain.yaml"
    )
    params = get_module_config(load_primus_config(path), "pre_trainer").params
    from ..test_args import _validated

    _validated(params)
    assert selective_ac.keep_options() == (False, False)


def test_real_tiny_wan_gradients_match_full_ac(opts, kept_ops):
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    cfg = dict(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
        text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2,
    )  # fmt: skip

    def run(**kw):
        opts(activation_checkpointing=True, **kw)
        torch.manual_seed(0)
        model = PrimusWanTransformer(**cfg)
        assert len(model.ac_ffn_up_linears()) == 2 and all(
            type(m) is torch.nn.Linear for m in model.ac_ffn_up_linears()
        )
        model = fsdp.apply_activation_checkpointing(model)
        torch.manual_seed(1)
        lat, txt = torch.randn(1, 4, 2, 4, 4), torch.randn(1, 5, 16)  # 8 video tokens, 5 text tokens
        out = model(
            hidden_states=lat, timestep=torch.tensor([10.0]), encoder_hidden_states=txt, return_dict=False
        )[0]
        out.square().sum().backward()
        return [p.grad.clone() for p in model.parameters() if p.grad is not None]

    full = run()
    assert kept_ops == []
    selective = run(keep_self_attention_outputs=True, keep_ffn_up_outputs=True)
    # equal gradients alone would also hold if nothing were kept: 2 blocks keep 1 self-attention + 1 FFN-up each
    attention = [k for k in kept_ops if "scaled_dot_product" in k]
    ffn_up = [k for k in kept_ops if "kept_linear" in k]
    assert len(attention) == 2 and len(ffn_up) == 2 and len(kept_ops) == 4
    assert len(full) == len(selective) > 10
    for f, s in zip(full, selective):
        assert torch.equal(f, s)
