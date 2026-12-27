###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Packed variable-length batches on Wan, Qwen-Image and Flux (CPU, fp32, SDPA masked reference).

The reference is each sample run alone with only its real text tokens. The batch runs padded (the padding rows hold
random values, so any attention to them shows) with the varlen hook's processors and ``text_packing``. The Turbo
varlen kernel does not exist on CPU: a torch stand-in with the kernel's contract (THD tensors, ``cu_seqlens`` per
sequence) is injected, so the packing, gather and ``cu_seqlens`` of the Turbo route are checked against the same
reference. The real kernel is checked on a GPU by ``test_varlen_gpu.py``.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from primus.backends.diffusion.diffusers.attention import turbo, varlen  # noqa: E402
from primus.backends.diffusion.diffusers.data import packing as pk  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

LENGTHS = [2, 6, 4]  # text width 6, three different real lengths


@pytest.fixture(autouse=True)
def _varlen_on(fresh_options):
    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_attention": {"backend": "sdpa"}}
    )
    yield


def apply_hook(model):
    """Install the varlen build hook. Flux declares ``varlen=False`` (no data source feeds it a T5 mask), so the
    processor-level tests give it the capability for the call only."""
    import dataclasses
    from unittest import mock

    cls = type(model)
    caps = dataclasses.replace(cls.capabilities, varlen=True)
    with mock.patch.object(cls, "capabilities", caps):
        varlen.VarlenBuildHook().apply(model, None)


def make_wan():
    return tm.tiny_wan(seed=1)


def make_qwen():
    return tm.tiny_qwen_image(seed=1)


def make_flux():
    torch.manual_seed(1)
    return PrimusFluxTransformer(**tm.FLUX_CONFIG)


def batch_for(kind, lengths=LENGTHS, width=6):
    """``(latents, t, padded conditioning)`` and a per-sample slicer for the unpacked reference."""
    b = len(lengths)
    if kind == "wan":
        latents, t, cond = tm.wan_batch(b, seed=3)
        dim = tm.WAN_CONFIG["text_dim"]
    elif kind == "qwen":
        latents, t, cond = tm.qwen_batch(b, seed=3)
        dim = tm.QWEN_CONFIG["joint_attention_dim"]
    else:
        latents, t, cond = tm.flux_batch(b, seed=3)
        dim = 32
    g = torch.Generator().manual_seed(11)
    cond = dict(cond)
    cond["encoder_hidden_states"] = torch.randn(b, width, dim, generator=g)  # padding rows are NOT zero
    mask = torch.arange(width).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
    return latents, t, cond, mask


def packed_cond(cond, mask, kind):
    out = dict(cond)
    out[pk.CONDITIONING_KEY] = pk.TextPacking.from_mask(mask).as_dict()
    if kind == "qwen":
        out["encoder_hidden_states_mask"] = mask
    return out


def alone(cond, b, n, kind):
    out = {k: v for k, v in cond.items() if k != "encoder_hidden_states_mask"}
    out["encoder_hidden_states"] = cond["encoder_hidden_states"][b : b + 1, :n]
    for k in ("pooled_projections",):
        if k in out:
            out[k] = out[k][b : b + 1]
    if "img_shapes" in out:
        out["img_shapes"] = out["img_shapes"][:1]
    return out


def unpacked_outputs(model, kind, latents, t, cond, lengths):
    return torch.cat(
        [
            model.predict(latents[b : b + 1], t[b : b + 1], alone(cond, b, n, kind))
            for b, n in enumerate(lengths)
        ]
    )


MAKERS = {"wan": make_wan, "qwen": make_qwen, "flux": make_flux}


def hooked(kind):
    model = MAKERS[kind]()
    apply_hook(model)
    return model


@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_packed_equals_unpacked_forward(kind):
    latents, t, cond, mask = batch_for(kind)
    ref = unpacked_outputs(MAKERS[kind](), kind, latents, t, cond, LENGTHS)
    out = hooked(kind).predict(latents, t, packed_cond(cond, mask, kind))
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_padding_is_visible_without_the_hook(kind):
    """The test discriminates: the same padded batch on the stock model (no varlen) differs from the reference."""
    latents, t, cond, mask = batch_for(kind)
    ref = unpacked_outputs(MAKERS[kind](), kind, latents, t, cond, LENGTHS)
    stock_cond = {k: v for k, v in cond.items()}
    if kind == "qwen":
        stock_cond["encoder_hidden_states_mask"] = None
    out = MAKERS[kind]().predict(latents, t, stock_cond)
    assert (out - ref).abs().max() > 1e-3


@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_padding_values_do_not_matter(kind):
    latents, t, cond, mask = batch_for(kind)
    model = hooked(kind)
    base = model.predict(latents, t, packed_cond(cond, mask, kind))
    other = dict(cond)
    noise = torch.randn_like(cond["encoder_hidden_states"]) * 100
    other["encoder_hidden_states"] = torch.where(mask.unsqueeze(-1), cond["encoder_hidden_states"], noise)
    again = model.predict(latents, t, packed_cond(other, mask, kind))
    torch.testing.assert_close(again, base, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_packed_loss_and_gradient_equal_the_unpacked_mean(kind):
    latents, t, cond, mask = batch_for(kind)
    target = torch.randn_like(latents)

    def loss_of(model, lat, tt, cc, tgt):
        return F.mse_loss(model.predict(lat, tt, cc), tgt)

    ref_model = MAKERS[kind]()
    losses = [
        loss_of(ref_model, latents[b : b + 1], t[b : b + 1], alone(cond, b, n, kind), target[b : b + 1])
        for b, n in enumerate(LENGTHS)
    ]
    ref_loss = torch.stack(losses).mean()
    ref_loss.backward()
    model = hooked(kind)
    loss = loss_of(model, latents, t, packed_cond(cond, mask, kind), target)
    loss.backward()
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-7)
    # every parameter, not only the attention ones: text embedders, norms, projections and the output head must not
    # see the padded rows either
    grads = dict(model.named_parameters())
    ref_with_grad = {n for n, p in ref_model.named_parameters() if p.grad is not None}
    assert ref_with_grad == {n for n, p in grads.items() if p.grad is not None}
    assert any("attn" not in n for n in ref_with_grad)
    for name, p in ref_model.named_parameters():
        if p.grad is not None:
            torch.testing.assert_close(
                grads[name].grad, p.grad, rtol=1e-4, atol=1e-6, msg=lambda m: f"{name}: {m}"
            )


def test_a_full_length_batch_is_unchanged():
    latents, t, cond, mask = batch_for("wan", lengths=[6, 6, 6])
    plain = make_wan().predict(latents, t, cond)
    out = hooked("wan").predict(latents, t, packed_cond(cond, mask, "wan"))
    torch.testing.assert_close(out, plain, rtol=1e-5, atol=1e-6)


def test_predict_without_the_packing_is_refused_not_silently_padded():
    latents, t, cond, mask = batch_for("wan")
    with pytest.raises(ValueError, match="text_packing"):
        hooked("wan").predict(latents, t, cond)


def test_qwen_padded_text_without_a_mask_is_refused():
    latents, t, cond, mask = batch_for("qwen")
    c = packed_cond(cond, mask, "qwen")
    c["encoder_hidden_states_mask"] = None
    with pytest.raises(ValueError, match="encoder_hidden_states_mask"):
        hooked("qwen").predict(latents, t, c)


def test_processors_are_passthrough_outside_a_forward_and_idempotent():
    model = hooked("wan")
    apply_hook(model)  # twice: no double wrapping
    procs = [m.processor for m, _, _ in varlen.attention_sites(model)]
    assert all(
        isinstance(p, varlen.VarlenProcessor) and not isinstance(p.inner, varlen.VarlenProcessor)
        for p in procs
    )
    latents, t, cond, mask = batch_for("wan", lengths=[6, 6, 6])
    # calling the transformer itself (not predict) opens no state: stock behaviour
    assert varlen.current_state() is None
    ref = make_wan()(
        hidden_states=latents, timestep=t * 1000, encoder_hidden_states=cond["encoder_hidden_states"],
        return_dict=False,
    )[0]  # fmt: skip
    out = model(
        hidden_states=latents, timestep=t * 1000, encoder_hidden_states=cond["encoder_hidden_states"],
        return_dict=False,
    )[0]  # fmt: skip
    torch.testing.assert_close(out, ref)


def test_sites_per_model():
    assert [k for _, k, _ in varlen.attention_sites(make_wan())] == ["cross"] * 2
    q = varlen.attention_sites(make_qwen())
    assert [(k, inj) for _, k, inj in q] == [("joint", False)] * 2
    f = varlen.attention_sites(make_flux())
    assert [(k, inj) for _, k, inj in f] == [("joint", True)] * 2  # one double + one single block


# ------------------------------------------------------------------ the Turbo route with a torch stand-in kernel
def fake_varlen_kernel(calls):
    def kernel_factory(deterministic):
        def kernel(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None):
            assert cu_q.dtype == torch.int32 and cu_k.dtype == torch.int32
            assert q.dim() == k.dim() == v.dim() == 3  # THD
            assert int(max_k) == int((cu_k[1:] - cu_k[:-1]).max()) and int(max_q) == int(
                (cu_q[1:] - cu_q[:-1]).max()
            )
            calls.append((tuple(cu_q.tolist()), tuple(cu_k.tolist())))
            out = torch.empty_like(q)
            for i in range(len(cu_q) - 1):
                qs, ks = slice(int(cu_q[i]), int(cu_q[i + 1])), slice(int(cu_k[i]), int(cu_k[i + 1]))
                o = F.scaled_dot_product_attention(
                    q[qs].transpose(0, 1)[None], k[ks].transpose(0, 1)[None], v[ks].transpose(0, 1)[None],
                    scale=softmax_scale,
                )  # fmt: skip
                out[qs] = o[0].transpose(0, 1)
            return out

        return kernel

    return kernel_factory


@pytest.fixture
def turbo_route(monkeypatch, request):
    """diffusers' FLASH/AITER entries replaced by a Primus-Turbo-owned override (whose kernel must not run), then
    wrapped by the varlen dispatch; the varlen kernel is the torch stand-in. Everything restored afterwards.
    """
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    reg = _AttentionBackendRegistry
    saved = dict(reg._backends)

    def restore():
        reg._backends.clear()
        reg._backends.update(saved)

    request.addfinalizer(restore)
    calls = []
    monkeypatch.setattr(varlen, "_turbo_varlen_kernel", fake_varlen_kernel(calls))
    monkeypatch.setattr(varlen, "_kernel_serves", lambda q: True)
    monkeypatch.setattr(varlen, "_probe_turbo_varlen", lambda: None)

    def stock(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, window_size=None,
              return_lse=False, _parallel_config=None, **kw):  # fmt: skip
        raise AssertionError("a masked call must not reach the stock backend")

    def plain_kernel(q, k, v, softmax_scale=None, causal=False):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale
        ).transpose(1, 2)

    for name_str, supports_window in db.TARGET_BACKENDS:
        name = getattr(AttentionBackendName, name_str, None)
        if name is None or name not in reg._backends:  # this diffusers has no AITER backend
            continue
        reg._backends[name] = db.make_override(
            stock,
            name.value,
            supports_window,
            kernel=plain_kernel,
            override_name=db.OVERRIDE_FLASH,
            log_prefix="[t]",
        )
    return calls


def with_flash_backend(model):
    from diffusers.models.attention_dispatch import AttentionBackendName

    for module, _, _ in varlen.attention_sites(model):
        module.processor._attention_backend = AttentionBackendName.FLASH
    return model


@pytest.mark.parametrize("kind", ["wan", "qwen", "flux"])
def test_turbo_route_matches_the_reference_and_uses_host_cu_seqlens(kind, turbo_route, fresh_options):
    fresh_options.load(
        {"primus_diffusion_varlen": {"enable": True}, "primus_diffusion_attention": {"backend": "flash"}}
    )
    latents, t, cond, mask = batch_for(kind)
    ref = unpacked_outputs(MAKERS[kind](), kind, latents, t, cond, LENGTHS)
    model = MAKERS[kind]()
    apply_hook(model)
    with_flash_backend(model)
    out = model.predict(latents, t, packed_cond(cond, mask, kind))
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    assert turbo_route, "the varlen kernel was never called"
    varlen.uninstall_dispatch()
    # the cross-attention (Wan) keys are the real text only; the joint (Flux/Qwen) keys add the image tokens
    cu_k = turbo_route[0][1]
    if kind == "wan":
        assert cu_k == (0, 2, 8, 12)
    else:
        n_img = 16
        assert cu_k[-1] == sum(n + n_img for n in LENGTHS)


def test_install_dispatch_needs_the_turbo_override_and_is_idempotent(turbo_route):
    n = varlen.install_dispatch()
    assert n >= 1 and varlen.install_dispatch() == 0
    assert varlen.uninstall_dispatch() == n


def test_key_unset_the_varlen_hook_installs_its_dispatch_when_the_attention_hook_installed_flash(
    turbo_route, fresh_options, monkeypatch
):
    """The default backend is Turbo flash. A varlen hook that read its own ``sdpa`` default would leave the key-padding
    mask to reach the Turbo override, which sends it to its torch SDPA fallback, so the varlen kernel would never run.
    """
    # the attention key stays unset: the default is what is tested
    fresh_options.load({"primus_diffusion_varlen": {"enable": True}})
    from diffusers.models import attention_dispatch as ad

    # set_attention_backend("flash") checks the package flag; the default is the one the flash-default change ships
    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)
    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "flash")
    monkeypatch.setattr(db, "check_turbo_attention", lambda fp8=False: None)
    # turbo_route owns the registry entries already
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: True)
    assert not fresh_options.explicit("primus_diffusion_attention.backend")
    model = make_wan()
    turbo.AttentionBuildHook().apply(model, None)
    assert turbo.installed_backend() == "flash"
    apply_hook(model)
    assert varlen.uninstall_dispatch() >= 1  # install_dispatch ran: its wrappers were in place


def test_key_unset_and_turbo_unusable_varlen_stays_on_masked_sdpa(turbo_route, fresh_options, monkeypatch):
    """The attention hook fell back to sdpa, so the varlen hook must not probe the Turbo kernel or wrap the registry."""
    # the attention key stays unset: the default is what is tested
    fresh_options.load({"primus_diffusion_varlen": {"enable": True}})

    def refuse(fp8=False):
        raise ImportError("no Primus-Turbo here")

    monkeypatch.setattr(turbo, "DEFAULT_BACKEND", "flash")
    monkeypatch.setattr(db, "check_turbo_attention", refuse)
    probes = []
    monkeypatch.setattr(varlen, "_probe_turbo_varlen", lambda: probes.append(1))
    model = make_wan()
    turbo.AttentionBuildHook().apply(model, None)
    assert turbo.installed_backend() == "sdpa"
    apply_hook(model)
    assert probes == [] and varlen.uninstall_dispatch() == 0


def test_install_dispatch_refuses_an_unowned_backend():
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    entry = _AttentionBackendRegistry._backends[AttentionBackendName.FLASH]
    assert getattr(entry, db.MARKER, None) is None  # stock in this process
    with pytest.raises(RuntimeError, match="Primus-Turbo flash override"):
        varlen.install_dispatch()


def test_unmasked_and_foreign_calls_pass_through_the_dispatch_wrapper(turbo_route):
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    varlen.install_dispatch()
    try:
        fn = _AttentionBackendRegistry._backends[AttentionBackendName.FLASH]
        q = torch.randn(1, 4, 2, 8)
        out = fn(q, q, q)  # no varlen state, no mask: the Turbo override's plain kernel
        ref = F.scaled_dot_product_attention(
            q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)
        ).transpose(1, 2)
        torch.testing.assert_close(out, ref)
        assert not turbo_route
    finally:
        varlen.uninstall_dispatch()


def test_masked_sdpa_fallback_when_the_kernel_does_not_serve(monkeypatch):
    """fp32 / CPU tensors never reach the kernel: the key-padding mask goes to SDPA."""
    monkeypatch.setattr(
        varlen, "_turbo_varlen_kernel", lambda d: (_ for _ in ()).throw(AssertionError("kernel"))
    )
    p = pk.TextPacking([2, 3], text_len=3)
    state = varlen.VarlenState(p, text_len=3)
    kp = state.key_padding(pk.KeyLayout(3, 0))
    q, k, v = (torch.randn(2, 4, 2, 8) for _ in range(3))
    k3, v3 = k[:, :3], v[:, :3]
    out = varlen.varlen_attention(q, k3, v3, kp)
    ref = varlen.masked_sdpa(q, k3, v3, kp.mask)
    torch.testing.assert_close(out, ref)
    assert not torch.allclose(
        out,
        F.scaled_dot_product_attention(q.transpose(1, 2), k3.transpose(1, 2), v3.transpose(1, 2)).transpose(
            1, 2
        ),
    )


def test_the_kernel_wrapper_clones_cu_seqlens(monkeypatch):
    import sys
    import types

    seen = []

    def fake(q, k, v, cu_q, cu_k, mq, mk, softmax_scale=None, causal=False, deterministic=False):
        seen.append((cu_q, cu_k, causal, deterministic))
        return q

    mod = types.ModuleType("primus_turbo.pytorch.ops")
    mod.flash_attn_varlen_func = fake
    for name in ("primus_turbo", "primus_turbo.pytorch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", mod)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    q = torch.zeros(2, 1, 4)
    varlen._turbo_varlen_kernel(True)(q, q, q, cu, cu, 2, 2, softmax_scale=0.5)
    ((cq, ck, causal, det),) = seen  # noqa: E203
    assert cq is not cu and ck is not cu and not causal and det


def test_masked_sdpa_equals_each_sample_attending_to_its_own_real_keys():
    """Independent of the code under test: per-sample attention over ``k[b, :n]`` alone."""
    torch.manual_seed(0)
    lengths = [2, 5, 3]
    p = pk.TextPacking(lengths, text_len=5)
    kp = varlen.VarlenState(p, text_len=5).key_padding(pk.KeyLayout(5, 0))
    q, k, v = torch.randn(3, 4, 2, 8), torch.randn(3, 5, 2, 8), torch.randn(3, 5, 2, 8)
    out = varlen.varlen_attention(q, k, v, kp)  # fp32 CPU: the masked-SDPA path
    for b, n in enumerate(lengths):
        ref = F.scaled_dot_product_attention(
            q[b : b + 1].transpose(1, 2), k[b : b + 1, :n].transpose(1, 2), v[b : b + 1, :n].transpose(1, 2)
        ).transpose(1, 2)
        torch.testing.assert_close(out[b : b + 1], ref)


class _Recorder:
    """A stand-in processor that records how it was called."""

    def __init__(self):
        self.calls = []

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        self.calls.append((encoder_hidden_states, attention_mask))
        return hidden_states


@pytest.mark.parametrize("style", ["positional", "keyword"])
def test_processor_injects_the_mask_in_either_call_style(style):
    rec = _Recorder()
    proc = varlen.VarlenProcessor(rec, "cross")
    p = pk.TextPacking([2, 3], text_len=4)
    state = varlen.VarlenState(p, text_len=4)
    h, e = torch.zeros(2, 5, 8), torch.zeros(2, 4, 8)
    with varlen.use_state(state):
        if style == "positional":
            proc(None, h, e, None, None)
        else:
            proc(None, h, encoder_hidden_states=e, rotary_emb=None)
        with pytest.raises(ValueError, match="already carries"):
            proc(None, h, e, torch.ones(2, 1, 1, 4, dtype=torch.bool), None)
    ((_, mask),) = rec.calls  # noqa: E203
    assert mask.dtype == torch.bool and mask.shape == (2, 1, 1, 4)
    assert mask[:, 0, 0].tolist() == [[True, True, False, False], [True, True, True, False]]
    rec.calls.clear()
    proc(None, h, e, None, None)  # no state: untouched
    assert rec.calls == [(e, None)]


def test_dispatch_wrapper_only_serves_the_active_key_padding_mask(monkeypatch):
    p = pk.TextPacking([2, 3], text_len=3)
    kp = varlen.VarlenState(p, text_len=3).key_padding(pk.KeyLayout(3, 0))
    seen = []
    served = []

    def inner(query, key, value, attn_mask=None, **kw):
        seen.append(attn_mask)
        return "inner"

    monkeypatch.setattr(varlen, "varlen_attention", lambda *a, **k: served.append(1) or "varlen")
    fn = varlen._wrap_backend(inner, False)
    q = torch.zeros(2, 4, 2, 8)
    k = torch.zeros(2, 3, 2, 8)
    other_shape = torch.ones(2, 1, 4, 3, dtype=torch.bool)  # a per-query mask is not a key-padding mask
    same_shape_other = kp.mask.clone()  # a mask of the right shape and content from another source (F6)
    token = varlen._ACTIVE.set((kp, True))
    try:
        assert fn(q, k, k, attn_mask=kp.mask) == "varlen"
        assert fn(q, k, k, attn_mask=other_shape) == "inner"
        assert fn(q, k, k, attn_mask=kp.mask, is_causal=True) == "inner"
        assert fn(q, k, k, attn_mask=same_shape_other) == "inner"  # exact: only the injected object is served
    finally:
        varlen._ACTIVE.reset(token)
    token = varlen._ACTIVE.set(
        (kp, False)
    )  # Qwen-Image: the model builds its own mask, shape and dtype decide
    try:
        assert fn(q, k, k, attn_mask=same_shape_other) == "varlen"
        assert fn(q, k, k, attn_mask=other_shape) == "inner"  # not exact: shape and dtype must still match
    finally:
        varlen._ACTIVE.reset(token)
    assert fn(q, k, k, attn_mask=kp.mask) == "inner"  # no active key padding: the original path
    assert len(served) == 2 and len(seen) == 5
