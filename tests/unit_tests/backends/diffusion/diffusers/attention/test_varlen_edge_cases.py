###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Varlen setup, checkpointing and refusal tests (CPU): activation checkpointing, batch-size / validation refusals, device-derived key tensors,
mask identity, TP refusal, fallback warning, empty-text error names."""

import logging

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.attention import varlen  # noqa: E402
from primus.backends.diffusion.diffusers.data import packing as pk  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.attention.test_varlen import (  # noqa: E402,F401
    LENGTHS,
    MAKERS,
    _varlen_on,
    batch_for,
    hooked,
    packed_cond,
    turbo_route,
    with_flash_backend,
)


# ------------------------------------------------------------------ activation checkpointing
def _loss(model, latents, t, cond, target):
    return F.mse_loss(model.predict(latents, t, cond), target)


def _run(kind, ac, route, keep_attention=False):
    """``(loss, {param name: grad})`` of one packed batch; ``ac``: through the real apply_activation_checkpointing."""
    from primus.backends.diffusion.diffusers.distributed import fsdp

    latents, t, cond, mask = batch_for(kind)
    torch.manual_seed(5)
    target = torch.randn_like(latents)
    model = hooked(kind)
    if route == "turbo":
        with_flash_backend(model)
    if ac:
        fsdp.apply_activation_checkpointing(model)
    loss = _loss(model, latents, t, packed_cond(cond, mask, kind), target)
    loss.backward()
    grads = {
        n.replace("_checkpoint_wrapped_module.", ""): p.grad.clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return loss.detach(), grads


@pytest.mark.parametrize("route", ["sdpa", "turbo"])
@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_activation_checkpointing_gives_the_same_loss_and_gradients(kind, route, request, fresh_options):
    """The block is recomputed inside backward(), after predict returned: the recompute must see the varlen state."""
    sections = {
        "primus_diffusion_varlen": {"enable": True},
        "primus_diffusion_attention": {"backend": "sdpa"},
    }
    if route == "turbo":
        request.getfixturevalue("turbo_route")
        sections["primus_diffusion_attention"] = {"backend": "flash"}
    fresh_options.load({**sections, "primus_diffusion_parallel": {"activation_checkpointing": True}})
    ref_loss, ref = _run(kind, ac=False, route=route)
    loss, grads = _run(kind, ac=True, route=route)
    if route == "turbo":
        varlen.uninstall_dispatch()
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-7)
    assert set(grads) == set(ref) and len(ref) > 10
    for name, g in ref.items():
        torch.testing.assert_close(grads[name], g, rtol=1e-5, atol=1e-7, msg=lambda m: f"{name}: {m}")


def test_the_recompute_reaches_the_varlen_kernel(turbo_route, fresh_options):
    """Under AC the varlen kernel runs twice per layer (forward and recompute); without the holder it would not."""
    fresh_options.load(
        {
            "primus_diffusion_varlen": {"enable": True},
            "primus_diffusion_attention": {"backend": "flash"},
            "primus_diffusion_parallel": {"activation_checkpointing": True},
        }
    )
    _run("wan", ac=False, route="turbo")
    plain = len(turbo_route)
    turbo_route.clear()
    _run("wan", ac=True, route="turbo")
    varlen.uninstall_dispatch()
    assert plain == 2 and len(turbo_route) == 2 * plain


def test_activation_checkpointing_with_kept_attention_outputs(fresh_options):
    fresh_options.load(
        {
            "primus_diffusion_varlen": {"enable": True},
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_parallel": {
                "activation_checkpointing": True,
                "keep_self_attention_outputs": True,
            },
        }
    )
    ref_loss, ref = _run("flux", ac=False, route="sdpa")
    loss, grads = _run("flux", ac=True, route="sdpa")
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-7)
    for name, g in ref.items():
        torch.testing.assert_close(grads[name], g, rtol=1e-5, atol=1e-7)


def _direct(model, latents, t, cond):
    return model(
        hidden_states=latents, timestep=t * 1000, encoder_hidden_states=cond["encoder_hidden_states"],
        return_dict=False,
    )[0]  # fmt: skip


def _two_microbatches(kind, ac):
    """One model, two ``predict`` calls with different text lengths, a backward after each (gradient accumulation)."""
    from primus.backends.diffusion.diffusers.distributed import fsdp

    model = hooked(kind)
    if ac:
        fsdp.apply_activation_checkpointing(model)
    losses = []
    for seed, lengths in ((5, LENGTHS), (6, [5, 1, 3])):
        latents, t, cond, mask = batch_for(kind, lengths=lengths)
        g = torch.Generator().manual_seed(seed)
        latents = latents + 0.1 * torch.randn(latents.shape, generator=g)
        cond["encoder_hidden_states"] = torch.randn(cond["encoder_hidden_states"].shape, generator=g)
        target = torch.randn(latents.shape, generator=g)
        loss = _loss(model, latents, t, packed_cond(cond, mask, kind), target)
        loss.backward()
        losses.append(loss.detach())
    grads = {
        n.replace("_checkpoint_wrapped_module.", ""): p.grad.clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return torch.stack(losses), grads


@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_ac_with_two_microbatches_of_different_lengths_matches_no_ac(kind, fresh_options):
    """The holder is replaced by each predict: the second micro-batch's recompute must read its own lengths."""
    fresh_options.load(
        {
            "primus_diffusion_varlen": {"enable": True},
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_parallel": {"activation_checkpointing": True},
        }
    )
    torch.manual_seed(0)
    ref_loss, ref = _two_microbatches(kind, ac=False)
    torch.manual_seed(0)
    loss, grads = _two_microbatches(kind, ac=True)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-7)
    assert set(grads) == set(ref) and len(ref) > 10
    for name, g in ref.items():
        torch.testing.assert_close(grads[name], g, rtol=1e-5, atol=1e-7, msg=lambda m: f"{name}: {m}")


def test_a_frozen_role_copied_from_a_varlen_model_runs_its_own_weights():
    """``engine.add_frozen_role(name)`` deep-copies the model. The varlen ``predict`` wrapper must follow the copy: a
    wrapper closed over the original model would make the frozen role answer with the live policy's weights, so a
    reference or KL term would be zero. Same check as ``test_frozen_reference_role`` in the engine tests, with varlen on.
    """
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    eng = DiffusersEngine(hooked("wan"), EngineConfig(lr=1e-3))
    eng.initialize()
    latents, t, cond, mask = batch_for("wan")
    cond = packed_cond(cond, mask, "wan")
    with torch.no_grad():
        before = eng.module.predict(latents, t, cond).clone()
    ref = eng.add_frozen_role("ref")
    assert all(not p.requires_grad for p in ref.parameters())
    with torch.no_grad():
        for p in eng.module.parameters():  # the policy moves on; the frozen role must not
            p.add_(0.05)
        live = eng.module.predict(latents, t, cond)
        frozen = ref.predict(latents, t, cond)
    assert not torch.allclose(live, before)
    torch.testing.assert_close(frozen, before)
    assert not torch.allclose(frozen, live)
    # the copy publishes its packing state on its own holder, not on the policy's
    assert ref._primus_varlen_holder is not eng.module._primus_varlen_holder
    assert ref._primus_varlen_holder.state is not None


def test_a_direct_forward_after_predict_is_a_passthrough_without_ac():
    """Without AC nothing is recomputed in backward, so a direct model call (no predict) after a predict records no
    state of its own and its backward never reads the holder's stale state. (With AC this is refused: see below.)
    """
    model = hooked("wan")
    latents, t, cond, mask = batch_for("wan")
    model.predict(latents, t, packed_cond(cond, mask, "wan"))  # leaves a state on the holder
    assert model._primus_varlen_holder.state is not None
    out = _direct(model, latents, t, cond)
    ref = _direct(MAKERS["wan"](), latents, t, cond)
    torch.testing.assert_close(out, ref)
    out.sum().backward()


def test_a_direct_forward_after_predict_with_ac_is_refused_clearly(fresh_options):
    from primus.backends.diffusion.diffusers.distributed import fsdp

    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_attention": {"backend": "sdpa"}}
    )
    model = hooked("wan")
    fsdp.apply_activation_checkpointing(model)
    latents, t, cond, mask = batch_for("wan")
    _direct(model, latents, t, cond)  # no predict yet: fine
    model.predict(latents, t, packed_cond(cond, mask, "wan")).sum().backward()
    with pytest.raises(RuntimeError, match="called directly .* after a predict"):
        _direct(model, latents, t, cond)
    with torch.no_grad():  # no backward, no recompute: allowed
        _direct(model, latents, t, cond)


def test_the_direct_call_guard_follows_a_deep_copy_of_the_model(fresh_options):
    """A frozen role is a deep copy of the model. The guard of a direct call (``model(...)`` after a ``predict`` under
    activation checkpointing) must read the copy's own holder: one that reads the original's would let the copy's
    stale-state call through, and refuse a copy that has not run a ``predict`` because the original had."""
    import copy

    from primus.backends.diffusion.diffusers.distributed import fsdp

    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_attention": {"backend": "sdpa"}}
    )
    latents, t, cond, mask = batch_for("wan")
    packed = packed_cond(cond, mask, "wan")
    model = hooked("wan")
    fsdp.apply_activation_checkpointing(model)
    twin = copy.deepcopy(model)  # copied before either has run a predict
    assert twin._primus_varlen_holder is not model._primus_varlen_holder
    twin.predict(latents, t, packed).sum().backward()  # a state on the copy's holder only
    assert model._primus_varlen_holder.state is None
    with pytest.raises(RuntimeError, match="called directly .* after a predict"):
        _direct(twin, latents, t, cond)
    model.predict(latents, t, packed).sum().backward()  # now the original has a state too
    other = copy.deepcopy(model)  # copied after the original's predict: it carries no state of its own
    assert other._primus_varlen_holder.state is None and model._primus_varlen_holder.state is not None
    _direct(other, latents, t, cond)  # nothing stale to recompute with: allowed
    with pytest.raises(RuntimeError, match="called directly .* after a predict"):
        _direct(model, latents, t, cond)  # the original is still refused


def test_in_backward_is_false_outside_and_true_inside_a_backward():
    seen = []

    class _BackwardSpy(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 1

        @staticmethod
        def backward(ctx, g):
            seen.append(varlen._in_backward())
            return g

    assert varlen._in_backward() is False
    x = torch.ones(2, requires_grad=True)
    _BackwardSpy.apply(x).sum().backward()
    assert seen == [True]


# ------------------------------------------------------------------ batch check, validation refusal
def test_predict_refuses_a_packing_for_another_batch_size():
    model = hooked("wan")
    latents, t, cond, mask = batch_for("wan")
    c = packed_cond(cond, mask, "wan")
    with pytest.raises(ValueError, match="packing is for a batch of 3"):
        model.predict(latents[:1], t[:1], dict(c, encoder_hidden_states=c["encoder_hidden_states"][:1]))


def test_predict_refuses_a_text_narrower_than_the_packing():
    model = hooked("wan")
    latents, t, cond, mask = batch_for("wan")
    c = packed_cond(cond, mask, "wan")
    c["encoder_hidden_states"] = c["encoder_hidden_states"][:, :4]
    with pytest.raises(ValueError, match="text width of 6"):
        model.predict(latents, t, c)


@pytest.mark.parametrize("n", [1, 50])
def test_refuses_validation_sampling(n, fresh_options):
    fresh_options.load({"primus_diffusion_varlen": {"enable": True}})
    options.declare("primus_diffusion_validation", "every_n_steps")
    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_validation": {"every_n_steps": n}}
    )
    with pytest.raises(ValueError, match="validation sampling"):
        varlen.validate_options({"parallelism": {}, "data": {"source": "latents"}})
    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_validation": {"every_n_steps": 0}}
    )
    varlen.validate_options({"parallelism": {}, "data": {"source": "latents"}})


# ------------------------------------------------------------------ TP refusal
@pytest.mark.parametrize("key", ["tp_size", "tensor_model_parallel_size", "tp_degree"])
def test_refuses_tensor_parallelism(key):
    with pytest.raises(ValueError, match="tensor parallelism"):
        varlen.validate_options({"parallelism": {key: 2}, "data": {"source": "latents"}})
    varlen.validate_options({"parallelism": {key: 1}, "data": {"source": "latents"}})


# ------------------------------------------------------------------ device-derived tensors, no host copies
@pytest.mark.parametrize("extra", [0, 5])
@pytest.mark.parametrize("width", [6, 9])
def test_device_derived_tensors_equal_the_host_built_ones(extra, width):
    p = pk.TextPacking([2, 6, 1, 4], text_len=6)
    d = p.as_dict()
    layout = pk.KeyLayout(width, extra)
    mask, cu_k, gather = p.key_tensors_on_device(layout, d["mask"], d["cu_seqlens"])
    assert torch.equal(mask, p.key_mask(layout))
    assert cu_k.dtype == torch.int32 and torch.equal(cu_k, p.cu_seqlens(layout))
    assert gather.dtype == torch.int64 and torch.equal(gather, p.gather_index(layout))


@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_predict_builds_no_key_tensor_from_host_ints(kind, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("host-built key tensor (a pageable host-to-device copy per forward)")

    latents, t, cond, mask = batch_for(kind)
    ref = hooked_ref(kind, latents, t, cond, mask)
    model = hooked(kind)
    packed = packed_cond(cond, mask, kind)  # the data thread builds the tensors on the host, once
    for name in ("key_mask", "cu_seqlens", "gather_index"):
        monkeypatch.setattr(pk.TextPacking, name, boom)
    out = model.predict(latents, t, packed)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


def hooked_ref(kind, latents, t, cond, mask):
    from tests.unit_tests.backends.diffusion.diffusers.attention.test_varlen import (
        unpacked_outputs,
    )

    return unpacked_outputs(MAKERS[kind](), kind, latents, t, cond, LENGTHS)


def test_without_engine_tensors_the_state_falls_back_to_host_ints():
    p = pk.TextPacking([2, 3], text_len=3)
    kp = varlen.VarlenState(p, text_len=3).key_padding(pk.KeyLayout(3, 4))
    d = p.as_dict()
    kp2 = varlen.VarlenState(p, text_len=3, text_mask=d["mask"], cu_text=d["cu_seqlens"]).key_padding(
        pk.KeyLayout(3, 4)
    )
    assert torch.equal(kp.mask, kp2.mask) and torch.equal(kp.gather_index, kp2.gather_index)


# ------------------------------------------------------------------ Qwen mask content
def test_qwen_joint_mask_built_by_diffusers_equals_the_packing_mask(turbo_route, fresh_options, monkeypatch):
    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_attention": {"backend": "flash"}}
    )
    latents, t, cond, mask = batch_for("qwen")
    model = hooked("qwen")
    with_flash_backend(model)
    seen = []
    orig = varlen._is_key_padding

    def spy(attn_mask, kp, key, exact=False):
        seen.append((attn_mask, kp.mask, exact))
        return orig(attn_mask, kp, key, exact)

    monkeypatch.setattr(varlen, "_is_key_padding", spy)
    model.predict(latents, t, packed_cond(cond, mask, "qwen"))
    varlen.uninstall_dispatch()
    assert seen and all(not exact for _, _, exact in seen)  # Qwen: the mask is the model's own
    for attn_mask, kp_mask, _ in seen:
        assert attn_mask is not kp_mask and torch.equal(attn_mask, kp_mask)
    assert turbo_route  # and it was served by the varlen kernel


@pytest.mark.parametrize("kind", ["wan", "flux"])
def test_injected_masks_are_served_by_identity(kind, turbo_route, fresh_options, monkeypatch):
    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_attention": {"backend": "flash"}}
    )
    latents, t, cond, mask = batch_for(kind)
    model = hooked(kind)
    with_flash_backend(model)
    seen = []
    orig = varlen._is_key_padding

    def spy(attn_mask, kp, key, exact=False):
        seen.append((attn_mask is kp.mask, exact))
        return orig(attn_mask, kp, key, exact)

    monkeypatch.setattr(varlen, "_is_key_padding", spy)
    model.predict(latents, t, packed_cond(cond, mask, kind))
    varlen.uninstall_dispatch()
    assert seen and all(ident and exact for ident, exact in seen)


# ------------------------------------------------------------------ fallback warning
def test_flash_fallback_warns_once(caplog, monkeypatch):
    monkeypatch.setattr(varlen, "_WARNED", set())
    p = pk.TextPacking([2, 3], text_len=3)
    kp = varlen.VarlenState(p, text_len=3).key_padding(pk.KeyLayout(3, 0))
    q, k = torch.randn(2, 4, 2, 8), torch.randn(2, 3, 2, 8)
    with caplog.at_level(logging.WARNING, logger=varlen.logger.name):
        varlen.varlen_attention(q, k, k, kp)
        varlen.varlen_attention(q, k, k, kp)
    msgs = [r.getMessage() for r in caplog.records if "does not serve" in r.getMessage()]
    assert len(msgs) == 1 and "masked SDPA" in msgs[0]


# ------------------------------------------------------------------ the build-time note
def test_semantics_note_says_what_changes():
    wan = varlen.semantics_note("PrimusWanTransformer", qwen=False, backend="sdpa")
    assert "changes the model function" in wan and "MLPerf" in wan
    assert "same function" in varlen.semantics_note("PrimusQwenImageTransformer", qwen=True, backend="flash")


def test_the_build_hook_logs_the_note(caplog):
    with caplog.at_level(logging.INFO, logger=varlen.logger.name):
        hooked("flux")
    assert any("changes the model function" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------ F10: names in the empty-row error
def test_empty_text_row_error_names_the_sample():
    mask = torch.tensor([[True, True, False], [False, False, False]])
    with pytest.raises(ValueError, match=r"samples: '/data/b\.meta'"):
        pk.lengths_from_mask(mask, ["/data/a.meta", "/data/b.meta"])


def test_varlen_adapter_names_the_sample_path():
    class Inner:
        def adapt(self, batch):
            return batch["latents"], {}

    raw = {
        "latents": torch.zeros(2),
        "text_mask": torch.tensor([[True, False], [False, False]]),
        "sample_paths": ["/x/0.meta", "/x/1.meta"],
        "video_paths": ["v0", "v1"],
    }
    with pytest.raises(ValueError, match="/x/1.meta"):
        pk.VarlenAdapter(Inner()).adapt(raw)


# ------------------------------------------------------------------ the GPU check helper runs (CPU dry run)
@pytest.mark.parametrize("kind", ["wan", "qwen"])
def test_the_gpu_check_helper_runs_on_cpu(kind, fresh_options):
    """Not a numerics check (both routes are masked SDPA on CPU): the GPU test's model helper is exercised."""
    from tests.unit_tests.backends.diffusion.diffusers.attention.test_varlen_gpu import (
        model_grads,
    )

    loss, grads = model_grads(kind, "sdpa", device="cpu", dtype=torch.float32)
    loss2, grads2 = model_grads(kind, "sdpa", device="cpu", dtype=torch.float32, ac=False)
    torch.testing.assert_close(loss, loss2, rtol=1e-5, atol=1e-7)
    assert set(grads) == set(grads2) and len(grads) > 10


def test_a_copy_made_after_a_predict_has_an_empty_holder_shared_by_its_processors(fresh_options):
    """``StateHolder`` copies as an empty holder (no ``VarlenState``, so none of its tensors is duplicated), and the
    copy's processors publish and read on that one new holder, not on the original's."""
    import copy

    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_attention": {"backend": "sdpa"}}
    )
    latents, t, cond, mask = batch_for("wan")
    model = hooked("wan")
    model.predict(latents, t, packed_cond(cond, mask, "wan"))
    assert model._primus_varlen_holder.state is not None
    twin = copy.deepcopy(model)
    assert twin._primus_varlen_holder is not model._primus_varlen_holder
    assert twin._primus_varlen_holder.state is None
    processors = [
        p
        for p in (getattr(m, "processor", None) for m in twin.modules())
        if isinstance(p, varlen.VarlenProcessor)
    ]
    assert processors and all(p.holder is twin._primus_varlen_holder for p in processors)
    assert copy.deepcopy(varlen.StateHolder()).state is None
