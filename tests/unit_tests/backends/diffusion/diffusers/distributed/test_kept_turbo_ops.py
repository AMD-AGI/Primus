###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Selective AC keeping op outputs by op identity: ``primus_automodel::kept_linear`` (FFN up, the real op, no Turbo) and
``ffn_down_gated_residual`` (``primus_diffusion_wan.ffn_down_fused``), eager and under ``torch.compile`` (CPU).

``ffn_down_gated_residual`` is in Primus-Turbo >= v0.8.0 (the public fused FFN-down op, AMD-AGI/Primus-Turbo#745); the ``ffn_down_fused`` tests use it when the build registers
it and a CPU ``torch.library`` fake of it otherwise (``fixtures/fake_turbo_ffn_down.py``), so they run in CI. The
``kept_linear`` tests run against the real op everywhere.
"""

import copy
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from primus.backends.automodel.models.wan import (  # noqa: E402  (registers the op)
    kept_linear,
)
from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fsdp,
    selective_ac,
)
from primus.backends.diffusion.diffusers.models.wan import (  # noqa: E402,F401  (declares the Wan options)
    ffn_down_fused,
)

SEC = "primus_diffusion_parallel"
WAN = "primus_diffusion_wan"


def have_ffn_down() -> bool:
    return selective_ac.load_turbo_ops() and bool(selective_ac.resolve_ops(selective_ac.FFN_DOWN_OPS))


#: the ``ffn_down_fused`` tests use Turbo's op when it is registered and the in-repo CPU fake
#: (``fixtures/fake_turbo_ffn_down.py``) otherwise, through ``ffn_down_turbo``
_REAL_FFN_DOWN = have_ffn_down()


@pytest.fixture
def ffn_down_turbo(monkeypatch):
    """``primus_turbo::ffn_down_gated_residual`` for the test: Turbo's own when the build registers it, else the in-repo
    fake. Yields ``{"down": n}``, the forward GEMMs run so far."""
    runs = {"down": 0}
    if _REAL_FFN_DOWN:
        import primus_turbo.pytorch.kernels.gated_residual.ffn_down_gated_residual_impl as down

        real = down.F.linear

        def linear(*a, **k):
            runs["down"] += 1
            return real(*a, **k)

        monkeypatch.setattr(down, "F", types.SimpleNamespace(linear=linear))
        yield runs
        return
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
        fake_turbo_ffn_down,
    )

    monkeypatch.setattr(selective_ac, "_turbo_import_error", None)
    with fake_turbo_ffn_down.installed(runs):
        yield runs


CFG = dict(
    patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
    text_dim=16, freq_dim=16, ffn_dim=32, num_layers=3,
)  # fmt: skip
COMPILE_GRAD_RTOL = (
    0.05  # kept: measured 1.3e-2 on a small tensor (bf16 autocast, Inductor vs eager); 1e-2 fails
)
TOKENS = 8  # 2 x 4 x 4 latents with patch (1, 2, 2)


def wan(dtype=torch.float32, seed=0, layers=None):
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    torch.manual_seed(seed)
    cfg = dict(CFG, num_layers=layers) if layers else CFG
    return PrimusWanTransformer(**cfg).to(dtype)


def forward(model, dtype=torch.float32):
    torch.manual_seed(1)
    lat, txt = torch.randn(1, 4, 2, 4, 4, dtype=dtype), torch.randn(1, 5, 16, dtype=dtype)
    return model(
        hidden_states=lat, timestep=torch.tensor([10.0]), encoder_hidden_states=txt, return_dict=False
    )[0]


def step(model, dtype=torch.float32, autocast=False):
    """One forward + backward; ``autocast`` runs the forward under bf16 autocast like the trainer's step."""
    if autocast:
        with torch.autocast("cpu", torch.bfloat16):
            out = forward(model, dtype)
    else:
        out = forward(model, dtype)
    out.float().square().sum().backward()
    return [p.grad.clone() for p in model.parameters() if p.grad is not None]


@pytest.fixture
def load(fresh_options):
    def setter(wan_opts=None, compile_on=False, **parallel):
        sections = {SEC: {"activation_checkpointing": True, **parallel}}
        if wan_opts:
            sections[WAN] = dict(wan_opts)
        if compile_on:
            sections["primus_diffusion_compile"] = {"enable": True}
        options.load(sections)

    return setter


@pytest.fixture
def spy(monkeypatch):
    """What each forward's policy kept: ``kept`` is ``[(op name, output tensor)]`` of the first-forward MUST_SAVE
    decisions (the recompute is not recorded)."""
    import torch.utils.checkpoint as ckpt

    kept = []
    real = ckpt.create_selective_checkpoint_contexts

    def wrapped(policy, *a, **k):
        def recording(ctx, func, *args, **kwargs):
            decision = policy(ctx, func, *args, **kwargs)
            if decision == ckpt.CheckpointPolicy.MUST_SAVE and not ctx.is_recompute:
                kept.append((str(func), getattr(ctx, "op_output", None)))
            return decision

        return real(recording, *a, **k)

    monkeypatch.setattr(ckpt, "create_selective_checkpoint_contexts", wrapped)
    return kept


@pytest.fixture
def op_runs(monkeypatch, ffn_down_turbo):
    """Executions of the two ops' Python bodies (their F.linear), i.e. real GEMM runs of the forward."""
    runs = ffn_down_turbo
    runs["up"] = 0
    real = kept_linear._linear

    def linear(*a, **k):
        runs["up"] += 1
        return real(*a, **k)

    monkeypatch.setattr(kept_linear, "_linear", linear)
    return runs


def build(model, compile_on=False):
    model = fsdp.apply_activation_checkpointing(model)
    if compile_on:
        chook.apply_compile(model, CompileConfig(enable=True, backend="inductor", fullgraph=True))
    return model


# ---- refusals and options (no Turbo needed) -------------------------------------------------------------


def test_compile_with_keep_ffn_up_is_allowed_without_turbo(load, monkeypatch):
    """The kept op is ``primus_automodel::kept_linear``: no Turbo, no compile refusal."""
    monkeypatch.setattr(selective_ac, "load_turbo_ops", lambda strict=True: False)
    load(keep_ffn_up_outputs=True, compile_on=True)
    assert selective_ac.keep_options() == (False, True)


def test_ffn_down_fused_is_declared_and_off_by_default(fresh_options):
    options.load({SEC: {"activation_checkpointing": True}})
    assert selective_ac.ffn_down_fused_option() is False
    options.load({SEC: {"activation_checkpointing": True}, WAN: {"ffn_down_fused": True}})
    options.validate()  # a declared key


def test_ffn_down_fused_needs_activation_checkpointing(fresh_options):
    options.load({WAN: {"ffn_down_fused": True}})
    with pytest.raises(ValueError, match="activation_checkpointing"):
        selective_ac.ffn_down_fused_option()


def test_ffn_down_fused_without_the_op_is_refused_not_silent(load, monkeypatch):
    monkeypatch.setattr(selective_ac, "load_turbo_ops", lambda strict=True: False)
    load(wan_opts={"ffn_down_fused": True})
    with pytest.raises(ValueError, match="Primus-Turbo >= v0.8.0 with primus_turbo::ffn_down_gated_residual"):
        selective_ac.ffn_down_fused_option()


def test_kept_op_requested_but_unregistered_fails_loudly_at_the_first_region(monkeypatch):
    """Not a silent "0 kept": a context that routes through kept_linear / fuses FFN-down refuses to open a region when
    the op is not registered."""
    monkeypatch.setattr(selective_ac, "load_turbo_ops", lambda strict=True: False)
    monkeypatch.setattr(selective_ac, "resolve_ops", lambda paths: frozenset())
    with pytest.raises(RuntimeError, match="primus_automodel::kept_linear"):
        selective_ac.SelectiveContext(False, True, False, routed_ffn_up=True)()
    with pytest.raises(RuntimeError, match="ffn_down_gated_residual"):
        selective_ac.SelectiveContext(False, False, True)()


def test_ops_are_imported_before_the_first_region(monkeypatch):
    calls = []
    monkeypatch.setattr(selective_ac, "load_turbo_ops", lambda strict=True: calls.append("load") or True)
    monkeypatch.setattr(selective_ac, "resolve_ops", lambda paths: calls.append("resolve") or frozenset())
    selective_ac.SelectiveContext(True, False)()
    assert calls == ["load", "resolve"]


# ---- policy: op identity only ---------------------------------------------------------------------------


@pytest.mark.usefixtures("ffn_down_turbo")
def test_policy_saves_by_op_identity_not_by_thread_state(monkeypatch):
    import torch.utils.checkpoint as ckpt

    captured = []
    monkeypatch.setattr(ckpt, "create_selective_checkpoint_contexts", lambda p: captured.append(p) or p)
    selective_ac.SelectiveContext(False, True, True, routed_ffn_up=True)()
    policy = captured[0]
    ctx = types.SimpleNamespace(is_recompute=False)
    up = torch.ops.primus_automodel.kept_linear.default
    down = torch.ops.primus_turbo.ffn_down_gated_residual.default
    assert policy(ctx, up) == ckpt.CheckpointPolicy.MUST_SAVE
    assert policy(ctx, down) == ckpt.CheckpointPolicy.MUST_SAVE
    assert policy(ctx, torch.ops.aten.addmm.default) == ckpt.CheckpointPolicy.PREFER_RECOMPUTE
    assert policy(ctx, torch.ops.aten.mm.default) == ckpt.CheckpointPolicy.PREFER_RECOMPUTE


# ---- the fused block --------------------------------------------------------------------------------------


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_block_forward_matches_the_stock_diffusers_block():
    """The copied block forward is the stock one up to the tail (guards a diffusers change)."""
    stock, fused = wan(torch.bfloat16, 0), wan(torch.bfloat16, 0)
    assert fused.use_ffn_down_fused() == CFG["num_layers"]
    torch.manual_seed(2)
    h = torch.randn(2, TOKENS, 32, dtype=torch.bfloat16)
    ctx = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    temb = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

    cfg = stock.config
    rope = WanRotaryPosEmbed(cfg.attention_head_dim, cfg.patch_size, cfg.rope_max_seq_len)
    rot = rope(torch.zeros(2, 4, 2, 4, 4, dtype=torch.bfloat16))
    with torch.no_grad():
        want = stock.blocks[0](h, ctx, temb, rot)
        got = fused.blocks[0](h, ctx, temb, rot)
    assert got.dtype == want.dtype == torch.bfloat16
    assert torch.equal(got, want)


def test_the_pinned_block_forward_digest_is_the_one_of_the_installed_diffusers():
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    from primus.backends.diffusion.diffusers.models import pinned_source

    assert pinned_source.digest(WanTransformerBlock.forward) == ffn_down_fused.BLOCK_FORWARD_DIGEST


@pytest.mark.usefixtures("ffn_down_turbo")
@pytest.mark.parametrize("how", ["changed", "wrapped"])
def test_fused_ffn_down_refuses_a_block_forward_that_is_not_the_pinned_diffusers_code(monkeypatch, how):
    import functools

    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    real = WanTransformerBlock.forward
    if how == "wrapped":  # another patch wrapped the stock forward

        @functools.wraps(real)
        def forward(self, *args):
            return real(self, *args)

    else:  # another release changed a statement

        def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
            return real(self, hidden_states, encoder_hidden_states, temb, rotary_emb) * 1.0

    monkeypatch.setattr(WanTransformerBlock, "forward", forward)
    model = wan(torch.bfloat16)
    with pytest.raises(
        ValueError, match=r"ffn_down_fused re-implements diffusers' WanTransformerBlock.forward"
    ):
        model.use_ffn_down_fused()


def _block_inputs(model):
    torch.manual_seed(2)
    h = torch.randn(2, TOKENS, 32, dtype=torch.bfloat16)  # under bf16 autocast the residual stream is bf16
    ctx = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    temb = torch.randn(2, 6, 32, dtype=torch.float32)
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

    cfg = model.config
    rope = WanRotaryPosEmbed(cfg.attention_head_dim, cfg.patch_size, cfg.rope_max_seq_len)
    return h, ctx, temb, rope(torch.zeros(2, 4, 2, 4, 4))


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_block_with_fp32_master_params_under_bf16_autocast_matches_the_stock_block():
    """the trainer's real path (fp32 masters, bf16 autocast). The fused block casts weight/bias to bf16 like
    autocast does for the stock F.linear: same output, and the gradient reaches the fp32 master."""
    stock, fused = wan(torch.float32, 0), wan(torch.float32, 0)
    assert fused.use_ffn_down_fused() == CFG["num_layers"]  # no bf16 refusal at build time
    h, ctx, temb, rot = _block_inputs(stock)
    outs, grads = [], []
    for model in (stock, fused):
        hh = h.clone().requires_grad_(True)
        with torch.autocast("cpu", torch.bfloat16):
            out = model.blocks[0](hh, ctx, temb, rot)
        out.float().square().sum().backward()
        outs.append(out)
        grads.append([p.grad.clone() for p in model.blocks[0].parameters()] + [hh.grad.clone()])
    assert outs[0].dtype == outs[1].dtype == torch.bfloat16
    assert torch.equal(outs[0], outs[1])
    down = fused.blocks[0].ffn.net[2]
    assert (
        down.weight.dtype == torch.float32 and down.weight.grad.dtype == torch.float32
    )  # grad on the master
    for f, p in zip(grads[1], grads[0]):
        assert f.dtype == p.dtype
        assert (f.float() - p.float()).norm() <= 0.05 * p.float().norm() + 1e-6


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_with_fp32_params_and_no_autocast_is_refused_at_the_first_forward():
    model = wan(torch.float32)
    model.use_ffn_down_fused()  # not refused at build: the dtype depends on the run's autocast
    with pytest.raises(ValueError, match="autocast"):
        with torch.no_grad():
            forward(model)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_trainer_path_fp32_load_ac_hook_then_bf16_autocast_step(load):
    """build through ActivationCheckpointBuildHook like the trainer (fp32 load, hook, autocast step)."""
    load(keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True})
    hook = fsdp.ActivationCheckpointBuildHook()
    model = wan(torch.float32)
    assert hook.applies(model, None)
    model = hook.apply(model, None)
    fused = step(model, autocast=True)
    load()
    plain = step(fsdp.ActivationCheckpointBuildHook().apply(wan(torch.float32), None), autocast=True)
    assert len(fused) == len(plain) > 10
    for f, p in zip(fused, plain):
        assert f.dtype == p.dtype == torch.float32
        assert (f - p).norm() <= 0.05 * p.norm() + 1e-6


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_refuses_a_per_token_gate():
    model = wan(torch.bfloat16)
    model.use_ffn_down_fused()
    with pytest.raises(ValueError, match="per-token"):
        model.predict(
            torch.zeros(1, 4, 2, 4, 4, dtype=torch.bfloat16),
            torch.zeros(1, TOKENS),
            {"encoder_hidden_states": torch.zeros(1, 5, 16, dtype=torch.bfloat16)},
        )
    from primus.backends.diffusion.diffusers.models.wan.ffn_down_fused import (
        fused_block_forward,
    )

    with pytest.raises(ValueError, match="per token"):
        fused_block_forward(model.blocks[0], None, None, torch.zeros(1, TOKENS, 6, 32), None)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_refuses_non_linear_down_projection():
    model = wan(torch.bfloat16)

    class Wrapped(torch.nn.Linear):
        pass

    down = model.blocks[0].ffn.net[2]
    wrapped = Wrapped(down.in_features, down.out_features).to(torch.bfloat16)
    model.blocks[0].ffn.net[2] = wrapped
    with pytest.raises(ValueError, match="plain nn.Linear"):
        model.use_ffn_down_fused()


# ---- P1: SAC under compile and eager: kept, not recomputed ----------------------------------------------------


@pytest.mark.parametrize("compile_on", [False, True], ids=["eager", "compiled"])
def test_ffn_up_is_kept_not_recomputed(load, spy, op_runs, compile_on):
    n = CFG["num_layers"]
    load(compile_on=compile_on, keep_ffn_up_outputs=True)
    selective_ac.keep_options()
    model = build(wan(), compile_on)
    grads = step(model)
    ffn_up = [t for name, t in spy if "kept_linear" in name]
    assert len(ffn_up) == n and len(spy) == n  # one FFN-up output per block, nothing else kept
    assert op_runs["up"] == n, op_runs  # B executions per step, not 2B (no recompute of the kept GEMM)

    load(compile_on=compile_on)  # full AC, same compile mode: the reference gradients
    reference = step(build(wan(), compile_on))
    assert len(grads) == len(reference) > 10
    for g, r in zip(grads, reference):
        assert torch.equal(g, r)  # keeping an output does not change the backward (fp32)


@pytest.mark.usefixtures("ffn_down_turbo")
@pytest.mark.parametrize("compile_on", [False, True], ids=["eager", "compiled"])
def test_ffn_down_fused_is_kept_and_its_output_aliases_the_next_checkpoint_input(
    load, spy, ffn_down_turbo, compile_on
):
    n = CFG["num_layers"]
    load(compile_on=compile_on, wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
    if compile_on:
        chook.apply_compile(model, CompileConfig(enable=True, backend="inductor", fullgraph=True))
    inputs, outputs = [], []
    for block in model.blocks:  # the checkpoint wrappers: their input is what the checkpoint saves
        block.register_forward_pre_hook(lambda m, a: inputs.append(a[0]))
        block.register_forward_hook(lambda m, a, out: outputs.append(out))
    grads = step(model, torch.bfloat16)
    kept = [t for name, t in spy if "ffn_down_gated_residual" in name]
    assert len(kept) == n and len(spy) == n  # nothing but the fused outputs is kept
    assert ffn_down_turbo["down"] == n, ffn_down_turbo  # forward GEMM ran B times (the recompute skipped it)

    # P3: the kept output IS the next block's checkpoint input (same storage, same bytes): keeping it is free
    for i, tensor in enumerate(kept):
        nxt = inputs[i + 1] if i + 1 < n else outputs[-1]
        assert tensor.untyped_storage().data_ptr() == nxt.untyped_storage().data_ptr() != 0
        assert tensor.data_ptr() == nxt.data_ptr()
        assert tensor.untyped_storage().nbytes() == nxt.untyped_storage().nbytes() == TOKENS * 32 * 2
    assert len(grads) > 10 and all(torch.isfinite(g.float()).all() for g in grads)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_ffn_down_fused_gradients_match_the_unfused_block(load, spy):
    load(wan_opts={"ffn_down_fused": True})
    fused = step(fsdp.apply_activation_checkpointing(wan(torch.bfloat16)), torch.bfloat16)
    load()
    plain = step(fsdp.apply_activation_checkpointing(wan(torch.bfloat16)), torch.bfloat16)
    assert len(fused) == len(plain)
    for f, p in zip(fused, plain):
        f, p = f.float(), p.float()
        assert (f - p).norm() <= 0.05 * p.norm() + 1e-6


def test_ffn_up_kept_bytes_are_one_up_projection_output_per_block(load, spy):
    load(keep_ffn_up_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    step(model)
    sizes = {t.numel() * t.element_size() for name, t in spy if "kept_linear" in name}
    assert sizes == {TOKENS * CFG["ffn_dim"] * 4}  # tokens x ffn_dim x fp32


# ---- routing -------------------------------------------------------------------------------------------


def test_only_ffn_up_linears_are_routed(load):
    load(keep_ffn_up_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    routed = [name for name, m in model.named_modules() if getattr(m, "_primus_ac_routed", False)]
    assert len(routed) == CFG["num_layers"]
    assert all(r.endswith("ffn.net.0.proj") for r in routed)


# ---- S1: activation_checkpointing_skip_last_blocks: only the checkpointed blocks are routed / fused --------------


SKIP = "activation_checkpointing_skip_last_blocks"


def _stock_forward(module):
    """True when ``module`` runs the class ``forward`` (no instance override from route / mark / fuse); a checkpoint
    wrapper is looked through to the block it wraps."""
    return "forward" not in vars(getattr(module, "_checkpoint_wrapped_module", module))


@pytest.mark.usefixtures("ffn_down_turbo")
def test_skipped_blocks_keep_the_stock_forward_routed_and_fused(load):
    """Skip 2 of 4: 2 routed + 2 fused blocks, and the skipped ones are untouched (S1: ``prepare`` used to switch all)."""
    load(keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True}, **{SKIP: 2})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16, layers=4))
    for i, block in enumerate(model.blocks):
        checkpointed = i < 2
        proj = block.ffn.net[0].proj
        assert getattr(proj, "_primus_ac_routed", False) is checkpointed, i
        assert getattr(block, "_primus_ffn_down_fused", False) is checkpointed, i
        assert _stock_forward(proj) is not checkpointed, i
        assert _stock_forward(block) is not checkpointed, i
        assert not hasattr(block, "_primus_ffn_down_op") or checkpointed, i


@pytest.mark.usefixtures("ffn_down_turbo")
def test_skipped_blocks_run_stock_ops_in_a_step(load, spy, op_runs):
    """Only the 2 checkpointed blocks execute the Turbo ops (and keep their outputs); the skipped 2 run stock F.linear."""
    load(keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True}, **{SKIP: 2})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16, layers=4))
    grads = step(model, torch.bfloat16)
    assert sum("kept_linear" in name for name, _ in spy) == 2
    assert sum("ffn_down_gated_residual" in name for name, _ in spy) == 2 and len(spy) == 4
    assert op_runs == {
        "up": 2,
        "down": 2,
    }, op_runs  # no recompute of the kept GEMMs; skipped blocks never call the ops
    assert len(grads) > 10 and all(torch.isfinite(g.float()).all() for g in grads)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_skip_all_blocks_routes_and_fuses_nothing(load):
    load(keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True}, **{SKIP: 3})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
    assert all(_stock_forward(b) and _stock_forward(b.ffn.net[0].proj) for b in model.blocks)


def test_skipped_blocks_are_not_routed_without_the_fused_down(load):
    """FFN-up keep alone, skip 2 of 4: the skipped blocks' FFN-up linears keep the stock forward."""
    load(keep_ffn_up_outputs=True, **{SKIP: 2})
    model = fsdp.apply_activation_checkpointing(wan(torch.float32, layers=4))
    routed = [getattr(b.ffn.net[0].proj, "_primus_ac_routed", False) for b in model.blocks]
    assert routed == [True, True, False, False]
    assert [_stock_forward(b.ffn.net[0].proj) for b in model.blocks] == [False, False, True, True]


@pytest.mark.usefixtures("ffn_down_turbo")
def test_without_skip_every_block_is_routed_and_fused(load):
    load(keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16, layers=4))
    assert all(not _stock_forward(b) and not _stock_forward(b.ffn.net[0].proj) for b in model.blocks)


def test_unroutable_up_projections_are_counted_and_all_unroutable_raises(load):
    class Lora(torch.nn.Linear):
        pass

    model = wan()
    for block in model.blocks:
        proj = block.ffn.net[0].proj
        block.ffn.net[0].proj = Lora(proj.in_features, proj.out_features)
    load(keep_ffn_up_outputs=True)
    with pytest.raises(ValueError, match="none of the FFN up-projections"):
        fsdp.apply_activation_checkpointing(model)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_first_forward_report_counts_ffn_down(load, spy, caplog):
    import logging

    caplog.set_level(logging.INFO)
    load(keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
    step(model, torch.bfloat16)
    step(model, torch.bfloat16)  # the second forward reopens the first region: the report is emitted
    text = " ".join(r.getMessage() for r in caplog.records)
    n = CFG["num_layers"]
    assert f"kept 0 self-attention output(s) and {n} FFN-up output(s) and {n} FFN-down output(s)" in text


# ---- instance forwards survive copy.deepcopy (the frozen reference / RL roles) -----------------------


def _zero_ffn(model):
    with torch.no_grad():
        for block in model.blocks:
            for p in block.ffn.parameters():
                p.zero_()


def _assert_copy_is_independent(original, dtype):
    clone = copy.deepcopy(original)
    with torch.no_grad():
        before = forward(clone, dtype).clone()
        _zero_ffn(original)
        after = forward(clone, dtype)
        zeroed = forward(original, dtype)
    assert torch.equal(before, after), "the copy computes with the live original's weights"
    assert not torch.equal(before, zeroed)  # the zeroing was visible to the original


def test_deepcopy_of_a_routed_model_uses_its_own_weights(load):
    load(keep_ffn_up_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    assert all(getattr(b.ffn.net[0].proj, "_primus_ac_routed", False) for b in model.blocks)
    _assert_copy_is_independent(model, torch.float32)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_deepcopy_of_a_fused_model_uses_its_own_weights(load):
    load(wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
    assert all(getattr(b, "_primus_ffn_down_fused", False) for b in model.blocks)
    _assert_copy_is_independent(model, torch.bfloat16)


# ---- only a missing primus_turbo counts as absent -----------------------------------------------------


def _fake_import(monkeypatch, exc, gpu):
    def raising():
        raise exc

    monkeypatch.setattr(selective_ac, "_import_turbo_ops", raising)
    monkeypatch.setattr(selective_ac, "_pin_device_before_import", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)


def test_missing_primus_turbo_is_absent_even_on_a_gpu_host(monkeypatch):
    _fake_import(
        monkeypatch, ModuleNotFoundError("No module named 'primus_turbo'", name="primus_turbo"), gpu=True
    )
    assert selective_ac.load_turbo_ops() is False
    assert "ModuleNotFoundError" in selective_ac.turbo_import_error()


def test_broken_turbo_import_raises_on_a_gpu_host(monkeypatch):
    _fake_import(monkeypatch, RuntimeError("undefined symbol: _ZN3foo"), gpu=True)
    with pytest.raises(RuntimeError, match="installed but broken") as info:
        selective_ac.load_turbo_ops()
    assert "undefined symbol" in str(info.value) and info.value.__cause__ is not None
    assert "undefined symbol" in selective_ac.turbo_import_error()  # recorded for the messages


def test_import_error_of_a_turbo_dependency_raises_on_a_gpu_host(monkeypatch):
    _fake_import(monkeypatch, ModuleNotFoundError("No module named 'triton'", name="triton"), gpu=True)
    with pytest.raises(RuntimeError, match="installed but broken"):
        selective_ac.load_turbo_ops()


def test_cpu_host_import_failure_stays_absent_and_recorded(monkeypatch):
    """A CPU-only host: Turbo's import fails with 'No CUDA GPUs are available': absent, never an error."""
    _fake_import(monkeypatch, RuntimeError("No CUDA GPUs are available"), gpu=False)
    assert selective_ac.load_turbo_ops() is False
    assert "No CUDA GPUs are available" in selective_ac.turbo_import_error()


def test_attention_only_keep_does_not_raise_on_a_broken_turbo(monkeypatch):
    """strict=False: the attention keep needs Turbo only when its backend is selected."""
    _fake_import(monkeypatch, RuntimeError("undefined symbol"), gpu=True)
    assert selective_ac.load_turbo_ops(strict=False) is False
    selective_ac.SelectiveContext(True, False)()  # resolves the attention ops without raising


def test_broken_turbo_on_a_gpu_host_fails_the_option_checks_loudly(load, monkeypatch):
    _fake_import(monkeypatch, RuntimeError("undefined symbol"), gpu=True)
    load(wan_opts={"ffn_down_fused": True})
    with pytest.raises(RuntimeError, match="installed but broken"):
        selective_ac.ffn_down_fused_option()


# ---- the Turbo import cannot open a context on GPU 0 --------------------------------------------------


def test_turbo_import_selects_the_ranks_device_first(monkeypatch):
    order = []
    monkeypatch.setenv("LOCAL_RANK", "5")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: order.append(("set_device", d)))
    monkeypatch.setattr(selective_ac, "_import_turbo_ops", lambda: order.append(("import", None)))
    assert selective_ac.load_turbo_ops() is True
    assert order == [("set_device", 5), ("import", None)]


def test_device_pin_is_skipped_without_a_launcher_rank_or_gpu(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: calls.append(d))
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    selective_ac._pin_device_before_import()
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    selective_ac._pin_device_before_import()
    assert calls == []


# ---- the first-forward report comes from a training forward -------------------------------------------


@pytest.mark.usefixtures("ffn_down_turbo")
def test_first_forward_report_ignores_no_grad_forwards(load, spy, caplog):
    import logging

    caplog.set_level(logging.INFO)
    load(keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
    with torch.no_grad():
        forward(model, torch.bfloat16)  # a rollout / reference / validation forward first
        forward(model, torch.bfloat16)
    assert not [r for r in caplog.records if "the first forward kept" in r.getMessage()]  # no false "kept 0"
    step(model, torch.bfloat16)
    step(model, torch.bfloat16)
    text = " ".join(r.getMessage() for r in caplog.records)
    n = CFG["num_layers"]
    assert f"kept 0 self-attention output(s) and {n} FFN-up output(s) and {n} FFN-down output(s)" in text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]  # the counts match the blocks


def test_report_warns_when_a_routed_kind_kept_a_different_count(caplog):
    import logging

    caplog.set_level(logging.INFO)
    context = selective_ac.SelectiveContext(False, True, True, routed_ffn_up=True)
    context.blocks = 3
    context.kept.update(ffn_up=3, ffn_down=0)
    context._report_first_forward()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "expected 3 kept ffn_down" in warnings[0]


# ---- build-time refusals --------------------------------------------------------------------


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_refuses_a_dtensor_weight(monkeypatch):
    model = wan(torch.bfloat16)
    monkeypatch.setattr(ffn_down_fused, "_is_dtensor", lambda t: t is model.blocks[1].ffn.net[2].weight)
    with pytest.raises(ValueError, match="tensor parallelism"):
        model.use_ffn_down_fused()


def test_dtensor_detection_sees_a_real_dtensor():
    dist = pytest.importorskip("torch.distributed")
    from torch.distributed.tensor import Replicate, distribute_tensor, init_device_mesh

    if not dist.is_initialized():
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        weight = distribute_tensor(torch.zeros(4, 4), mesh, [Replicate()])
        assert ffn_down_fused._is_dtensor(weight) and selective_ac._is_dtensor(weight)
        assert not ffn_down_fused._is_dtensor(torch.zeros(4, 4))
    finally:
        dist.destroy_process_group()


def test_all_dtensor_up_projections_are_reported_as_tensor_parallel(load, monkeypatch):
    monkeypatch.setattr(selective_ac, "_is_dtensor", lambda t: True)
    load(keep_ffn_up_outputs=True)
    with pytest.raises(ValueError, match="tensor parallelism"):
        fsdp.apply_activation_checkpointing(wan())


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_refuses_a_frozen_weight_lora():
    model = wan(torch.bfloat16)
    model.blocks[2].ffn.net[2].weight.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen.*needs_input_grad"):
        model.use_ffn_down_fused()


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_does_not_overwrite_a_hook_on_the_first_block():
    """Context parallelism installs its input split on ``blocks[0]`` as an instance forward (a diffusers hook); replacing
    it would silently drop the split. The option must refuse, and leave the hook in place."""
    from diffusers.hooks import HookRegistry, ModelHook

    calls = []

    class Split(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            calls.append(1)
            return args, kwargs

    model = wan(torch.bfloat16)
    HookRegistry.check_if_exists_or_initialize(model.blocks[0]).register_hook(Split(), "split")
    forward_before = vars(model.blocks[0])["forward"]
    with pytest.raises(ValueError, match="context parallelism"):
        model.use_ffn_down_fused()
    assert vars(model.blocks[0])["forward"] is forward_before
    assert not getattr(model.blocks[0], "_primus_ffn_down_fused", False)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_is_idempotent_on_its_own_forward():
    model = wan(torch.bfloat16)
    assert model.use_ffn_down_fused() == len(model.blocks)
    assert model.use_ffn_down_fused() == len(model.blocks)  # its own instance forward is not a foreign hook


def _trainer_args(**parallelism):
    from types import SimpleNamespace

    return SimpleNamespace(sections={"parallelism": parallelism, "data": {}, "training": {}})


def test_trainer_setup_refuses_ffn_down_fused_without_activation_checkpointing(fresh_options):
    """Setup, not the AC hook, refuses the option without AC: removing the setup call must fail this test."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({WAN: {"ffn_down_fused": True}})
    with pytest.raises(ValueError, match="activation_checkpointing"):
        DiffusersTrainer._validate_run_options(_trainer_args())


@pytest.mark.usefixtures("ffn_down_turbo")
def test_trainer_setup_refuses_ffn_down_fused_with_context_parallelism(load):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    load(wan_opts={"ffn_down_fused": True})
    with pytest.raises(ValueError, match="context parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=2))


def test_trainer_setup_refuses_fused_qkv_with_context_parallelism(load):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    load(wan_opts={"fused_qkv": True})
    with pytest.raises(ValueError, match="fused_qkv is not supported with context parallelism"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=2))
    DiffusersTrainer._validate_run_options(_trainer_args(sp_size=1))  # sp_size 1 passes


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_ffn_down_refuses_a_four_stage_ffn():
    model = wan(torch.bfloat16)
    model.blocks[0].ffn.net.append(torch.nn.Dropout(0.0))  # diffusers' final_dropout
    with pytest.raises(ValueError, match="stages"):
        model.use_ffn_down_fused()


# ---- more blocks than dynamo's 8-entry cache limit: no recompile ---------------------------------------


@pytest.mark.usefixtures("ffn_down_turbo")
def test_nine_blocks_under_compile_do_not_recompile(load):
    from torch._dynamo.utils import counters

    load(compile_on=True, keep_ffn_up_outputs=True, wan_opts={"ffn_down_fused": True})
    selective_ac.keep_options()
    torch._dynamo.reset()
    counters.clear()
    model = build(wan(torch.bfloat16, layers=9), compile_on=True)  # fullgraph=True: a graph break raises
    step(model, torch.bfloat16)
    step(model, torch.bfloat16)
    assert not counters["stats"].get("recompiles") and not counters.get("recompiles"), dict(
        counters["recompiles"]
    )
    assert counters["stats"]["unique_graphs"] <= 2, dict(
        counters["stats"]
    )  # forward (+ recompute): not one per block


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fp32_masters_under_bf16_autocast_compile_fullgraph_without_a_break(load, spy, ffn_down_turbo):
    """The ``safe`` policy (no ``bf16_all_gather``): fp32 parameters, bf16 autocast. ``_down_parameters`` reads
    ``torch.get_autocast_dtype`` while dynamo traces the block; ``fullgraph=True`` raises on a graph break there, the
    fused output is kept (not recomputed) on this autocast-cast path, and the compiled grads must match the eager ones
    (the cast is differentiable: they land on the fp32 masters)."""
    from torch._dynamo.utils import counters

    n = 2
    load(compile_on=True, wan_opts={"ffn_down_fused": True})
    torch._dynamo.reset()
    counters.clear()
    model = build(wan(torch.float32, layers=n), compile_on=True)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    grads = step(model, torch.float32, autocast=True)
    kept = [t for name, t in spy if "ffn_down_gated_residual" in name]
    assert len(kept) == n and len(spy) == n  # the fused outputs, nothing else, kept by op identity
    assert ffn_down_turbo["down"] == n, ffn_down_turbo  # the forward GEMM ran once per block: no recompute
    step(model, torch.float32, autocast=True)
    assert not counters["stats"].get("recompiles") and not counters.get("recompiles"), dict(
        counters["recompiles"]
    )
    assert not counters.get("graph_break"), dict(counters["graph_break"])
    assert all(g.dtype == torch.float32 for g in grads) and all(torch.isfinite(g).all() for g in grads)

    torch._dynamo.reset()
    load(wan_opts={"ffn_down_fused": True})
    eager = step(
        fsdp.apply_activation_checkpointing(wan(torch.float32, layers=n)), torch.float32, autocast=True
    )
    assert len(grads) == len(eager) > 10
    for g, e in zip(grads, eager):
        assert (g - e).norm() <= COMPILE_GRAD_RTOL * e.norm() + 1e-6


# ---- S1 with only the fused FFN-down (no kept_linear): the same routing checks as the combined tests above ----


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_only_skipped_blocks_keep_the_stock_forward(load):
    """Skip 2 of 4: 2 fused blocks; the skipped ones are untouched (S1: ``prepare`` used to switch all)."""
    load(wan_opts={"ffn_down_fused": True}, **{SKIP: 2})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16, layers=4))
    for i, block in enumerate(model.blocks):
        checkpointed = i < 2
        assert getattr(block, "_primus_ffn_down_fused", False) is checkpointed, i
        assert _stock_forward(block) is not checkpointed, i
        assert not hasattr(block, "_primus_ffn_down_op") or checkpointed, i


def test_fused_only_skipped_blocks_run_stock_ops_in_a_step(load, spy, ffn_down_turbo):
    load(wan_opts={"ffn_down_fused": True}, **{SKIP: 2})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16, layers=4))
    grads = step(model, torch.bfloat16)
    assert len(spy) == 2 and all("ffn_down_gated_residual" in name for name, _ in spy)
    assert ffn_down_turbo["down"] == 2, ffn_down_turbo  # no recompute; the skipped blocks never call the op
    assert len(grads) > 10 and all(torch.isfinite(g.float()).all() for g in grads)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_only_skip_all_blocks_fuses_nothing(load):
    load(wan_opts={"ffn_down_fused": True}, **{SKIP: 3})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
    assert all(_stock_forward(b) for b in model.blocks)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_only_without_skip_every_block_is_fused(load):
    load(wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16, layers=4))
    assert all(not _stock_forward(b) for b in model.blocks)


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fused_only_first_forward_report_counts_ffn_down(load, spy, caplog):
    import logging

    caplog.set_level(logging.INFO)
    load(wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
    step(model, torch.bfloat16)
    step(model, torch.bfloat16)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert f"{CFG['num_layers']} FFN-down output(s)" in text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# ---- L7: the count-based routing needs the model's blocks / linears to be the first checkpoint units ---------------


def _reversed_units(model):
    blocks = list(model.blocks)
    model.activation_checkpoint_units = lambda: list(reversed(blocks))  # not the order of ``blocks``
    return model


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fusing_refuses_a_model_whose_blocks_are_not_the_first_checkpoint_units(load):
    load(wan_opts={"ffn_down_fused": True}, **{SKIP: 1})
    with pytest.raises(ValueError, match="not the first checkpointed units"):
        fsdp.apply_activation_checkpointing(_reversed_units(wan(torch.bfloat16)))


def test_keeping_ffn_up_refuses_linears_that_are_not_in_the_first_checkpoint_units(load):
    load(keep_ffn_up_outputs=True, **{SKIP: 1})
    with pytest.raises(ValueError, match="not the first checkpointed units"):
        fsdp.apply_activation_checkpointing(_reversed_units(wan()))


@pytest.mark.usefixtures("ffn_down_turbo")
def test_the_unit_order_check_accepts_wan_with_and_without_skip(load):
    for skip in (0, 1, 2):
        load(wan_opts={"ffn_down_fused": True}, **{SKIP: skip})
        model = fsdp.apply_activation_checkpointing(wan(torch.bfloat16))
        assert sum(not _stock_forward(b) for b in model.blocks) == CFG["num_layers"] - skip


# ---- mutants: each of these fails when its mechanism is removed ----------------------------------------------


def _checkpointed_routed_mlp(context):
    """One kept_linear-routed Linear + GELU under non-reentrant checkpointing with ``context``; returns the forward
    GEMM runs of one forward + backward."""
    import torch.utils.checkpoint as ckpt

    runs = {"n": 0}
    real = kept_linear._linear

    def counting(*a, **k):
        runs["n"] += 1
        return real(*a, **k)

    linear = torch.nn.Linear(4, 6)
    assert selective_ac.route_linears([linear]) == 1
    x = torch.randn(2, 4, requires_grad=True)
    kept_linear._linear = counting
    try:
        out = ckpt.checkpoint(
            lambda t: torch.nn.functional.gelu(linear(t)), x, use_reentrant=False, context_fn=context
        )
        out.sum().backward()
    finally:
        kept_linear._linear = real
    return runs["n"]


def test_mutant_policy_saves_kept_linear_so_the_recompute_skips_the_gemm():
    context = selective_ac.SelectiveContext(False, True, False, routed_ffn_up=True)
    assert _checkpointed_routed_mlp(context) == 1  # kept: forward only
    assert context.kept_linear_ops == selective_ac.resolve_ops(selective_ac.KEPT_LINEAR_OPS) != frozenset()


def test_mutant_op_not_saved_recomputes_the_gemm():
    """The policy without kept_linear in its op set (the mutant): the GEMM runs again in the recompute."""
    context = selective_ac.SelectiveContext(False, True, False, routed_ffn_up=True)
    context.attention_ops = context.kept_linear_ops = frozenset()
    assert _checkpointed_routed_mlp(context) == 2


def test_mutant_route_skipped_is_caught_by_the_first_forward_report(load, spy, monkeypatch, caplog):
    """A route that returns its count but installs nothing keeps 0 FFN-up outputs: the report warns, never silent."""
    import logging

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(selective_ac, "route_linears", lambda linears: len(linears))
    load(keep_ffn_up_outputs=True)
    model = fsdp.apply_activation_checkpointing(wan())
    step(model)
    step(model)
    assert not [name for name, _ in spy if "kept_linear" in name]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(f"expected {CFG['num_layers']} kept ffn_up" in w for w in warnings), warnings


def test_dtensor_weight_linear_is_not_routed(monkeypatch):
    """The DTensor exclusion (AutoModel's route() lacks it): a DTensor-weight linear keeps the stock forward."""
    tp_linear, plain = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    monkeypatch.setattr(selective_ac, "_is_dtensor", lambda t: t is tp_linear.weight)
    assert selective_ac.route_linears([tp_linear, plain]) == 1
    assert _stock_forward(tp_linear) and not _stock_forward(plain)
    assert not getattr(tp_linear, "_primus_ac_routed", False) and plain._primus_ac_routed


def test_kept_linear_ops_resolve_without_a_turbo_import(monkeypatch):
    def refuse(strict=True):
        raise AssertionError("the kept_linear kind must not import Turbo")

    monkeypatch.setattr(selective_ac, "load_turbo_ops", refuse)
    context = selective_ac.SelectiveContext(False, True, False, routed_ffn_up=True)
    context()
    assert context.kept_linear_ops


def test_routed_forward_casts_to_the_autocast_dtype_and_grads_land_on_fp32_masters():
    linear = torch.nn.Linear(4, 6)
    selective_ac.route_linears([linear])
    x = torch.randn(2, 4)
    with torch.autocast("cpu", torch.bfloat16):
        out = linear(x)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert linear.weight.grad.dtype == torch.float32 and linear.bias.grad.dtype == torch.float32


@pytest.mark.usefixtures("ffn_down_turbo")
def test_fp32_master_path_hands_the_op_bf16_a_weight_resid_and_an_fp32_gate(load, monkeypatch):
    """The fake (and the real v0.8.0 wrapper) refuse other dtypes; assert what the Primus call passes under the trainer's
    fp32-master / bf16-autocast path."""
    import primus_turbo.pytorch.ops as turbo_ops

    seen = []
    real = turbo_ops.ffn_down_gated_residual

    def spy_op(a, weight, bias, resid, gate, *args, **kwargs):
        seen.append((a.dtype, weight.dtype, resid.dtype, gate.dtype))
        return real(a, weight, bias, resid, gate, *args, **kwargs)

    monkeypatch.setattr(turbo_ops, "ffn_down_gated_residual", spy_op)
    load(wan_opts={"ffn_down_fused": True})
    model = fsdp.apply_activation_checkpointing(wan(torch.float32))
    step(model, torch.float32, autocast=True)
    bf16 = torch.bfloat16
    assert seen and all(dtypes == (bf16, bf16, bf16, torch.float32) for dtypes in seen), seen


@pytest.mark.usefixtures("ffn_down_turbo")
def test_the_fake_enforces_the_v080_entry_checks():
    from primus_turbo.pytorch.ops import ffn_down_gated_residual as op

    bf = torch.bfloat16
    a, w = torch.zeros(1, 2, 3, dtype=bf), torch.zeros(4, 3, dtype=bf)
    r, g = torch.zeros(1, 2, 4, dtype=bf), torch.ones(1, 1, 4)
    assert op(a, w, None, r, g).shape == r.shape
    with pytest.raises(ValueError, match="must be bf16"):
        op(a.float(), w, None, r, g)
    with pytest.raises(ValueError, match="bad shapes"):
        op(a, w.t().contiguous(), None, r, g)
    with pytest.raises(ValueError, match="gate must be"):
        op(a, w, None, r, torch.ones(1, 1, 3))
    with pytest.raises(ValueError, match="wgrad_dtype"):
        op(a, w, None, r, g, wgrad_dtype=torch.float16)
