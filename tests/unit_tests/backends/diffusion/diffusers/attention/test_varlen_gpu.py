###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""GPU check of the Primus-Turbo variable-length route (skipped without a GPU; on a GPU a Primus-Turbo without
``flash_attn_varlen_func`` fails the tests).

The pairs it compares are described in ``docs/04-technical-guides/diffusion-models/diffusers/varlen.md``.

What is compared, and why for Wan and Flux the varlen model function differs from stock padded
attention (stock attends to the padding), so padded-vs-varlen is NOT a numerics check. The numerics check is the
two implementations of the SAME varlen semantics:

* the Turbo varlen kernel (``backend: flash``) vs masked SDPA with the same key-padding mask, forward AND backward
  (dq, dk, dv through the gather; parameter gradients of a multi-layer tiny model), activation checkpointing on,
  ``deterministic`` on and off, lengths including 1 and the full width, key layouts ``extra`` 0 and 64;
* the Turbo varlen kernel really ran: every test counts the calls of ``varlen._turbo_varlen_kernel`` and fails when there
  is none (a dispatch that does not recognise the call falls back to masked SDPA, which is the reference of the test);
* which Turbo varlen backend serves these calls is logged: the dispatcher is asked with the arguments of a non-causal
  call (``resolve_flash_attn_backend``). Turbo's default, FlyDSL, serves causal calls only, so these calls run on aiter.

Throughput is the only padded-vs-varlen comparison, and it is a run, not a test (see the docs).
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn.functional as F  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from primus.backends.diffusion.diffusers.attention import varlen  # noqa: E402
from primus.backends.diffusion.diffusers.data import packing as pk  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _require_turbo_varlen():
    """The module is skipped without a GPU (``pytestmark``); on a GPU host a missing varlen kernel is a failure."""
    try:
        varlen._probe_turbo_varlen()
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"Primus-Turbo flash_attn_varlen_func unavailable on a GPU host: {exc!r}", pytrace=False)


def turbo_varlen_backend() -> str:
    """The Turbo flash backend that serves the varlen calls of these tests (best effort; the module path and the
    dispatcher's arguments may differ between Turbo versions): the dispatcher is asked, without recording the choice,
    with what ``flash_attn_varlen_func`` passes for a non-causal bf16 call with ragged key lengths."""
    try:
        from primus_turbo.pytorch.kernels.attention import attention_impl

        q = torch.zeros(8, 4, 64, device="cuda", dtype=torch.bfloat16)
        cu_q = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        backend = attention_impl.resolve_flash_attn_backend(
            True,
            None,
            q=q,
            k=q,
            v=q,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=4,
            max_seqlen_k=5,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            bias=None,
            alibi_slopes=None,
            sink=None,
            record=False,
        )
        return str(backend)
    except Exception as exc:  # noqa: BLE001
        return f"unknown ({exc!r})"


@pytest.fixture(scope="module", autouse=True)
def _log_backend():
    _require_turbo_varlen()
    print(f"[varlen-gpu] Primus-Turbo varlen backend: {turbo_varlen_backend()}")


@pytest.fixture(autouse=True)
def _options_cleared_after_each_test(fresh_options):
    """``model_grads`` loads ``primus_diffusion_varlen.enable`` into the process-wide options: clear the loaded values
    after each test, so a later test in the same worker does not see the varlen option."""
    yield


@pytest.fixture
def kernel_calls(monkeypatch):
    """The list of calls of the Primus-Turbo varlen kernel (``varlen._turbo_varlen_kernel``) made by the test."""
    calls = []
    real = varlen._turbo_varlen_kernel

    def counting(deterministic):
        kernel = real(deterministic)

        def run(*args, **kwargs):
            calls.append(deterministic)
            return kernel(*args, **kwargs)

        return run

    monkeypatch.setattr(varlen, "_turbo_varlen_kernel", counting)
    return calls


# ------------------------------------------------------------------ kernel vs masked SDPA, forward and backward
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("extra", [0, 64])
@pytest.mark.parametrize("lengths", [[37, 128, 5], [1, 128, 1], [128, 128, 128]])
def test_kernel_matches_masked_sdpa_forward_and_backward(lengths, extra, deterministic, kernel_calls):
    torch.manual_seed(0)
    width, nq, heads, dim, b = 128, 192, 4, 64, len(lengths)
    layout = pk.KeyLayout(width, extra)
    packing = pk.TextPacking(lengths, width)
    d = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in packing.as_dict().items()}
    state = varlen.VarlenState(
        packing, text_len=width, device=torch.device("cuda"), text_mask=d["mask"], cu_text=d["cu_seqlens"]
    )
    kp = state.key_padding(layout)
    base = [
        torch.randn(b, n, heads, dim, device="cuda", dtype=torch.bfloat16)
        for n in (nq, layout.kv_len, layout.kv_len)
    ]
    a = [x.clone().requires_grad_(True) for x in base]
    r = [x.float().clone().requires_grad_(True) for x in base]
    out = varlen.varlen_attention(*a, kp, deterministic=deterministic)
    assert kernel_calls == [
        deterministic
    ], "the Primus-Turbo varlen kernel did not run: the comparison is SDPA vs SDPA"
    ref = varlen.masked_sdpa(*r, kp.mask)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    g = torch.randn_like(ref)
    out.backward(g.to(torch.bfloat16))
    ref.backward(g)
    for name, x, y in zip(
        ("dq", "dk", "dv"), a, r
    ):  # dk, dv: the gather's index_add backward; padded rows get 0
        torch.testing.assert_close(x.grad.float(), y.grad, rtol=5e-2, atol=5e-2, msg=lambda m: f"{name}: {m}")
    assert float(a[1].grad[0, lengths[0] : width].abs().max() if lengths[0] < width else 0.0) == 0.0


# ------------------------------------------------------------------ multi-layer tiny model, flash vs masked SDPA
def model_grads(kind, route, device="cuda", dtype=torch.bfloat16, ac=True, deterministic=False):
    """``(loss, {param name: grad})`` of one packed batch of a tiny multi-layer model; ``route``: ``flash`` (Turbo
    varlen through the diffusers dispatch) or ``sdpa`` (masked SDPA). Both are varlen semantics."""
    from primus.backends.diffusion.diffusers.distributed import fsdp

    make = tm.tiny_wan if kind == "wan" else tm.tiny_qwen_image
    batch = tm.wan_batch if kind == "wan" else tm.qwen_batch
    options.load(
        {
            "primus_diffusion_varlen": {"enable": True},
            "primus_diffusion_attention": {"backend": route, "deterministic": deterministic},
            "primus_diffusion_parallel": {"activation_checkpointing": ac},
        }
    )
    model = make(seed=1).to(device=device, dtype=dtype)
    lengths = [2, 6, 4, 1]
    b = len(lengths)
    latents, t, cond = batch(b, seed=3)
    g = torch.Generator().manual_seed(11)
    dim = cond["encoder_hidden_states"].shape[-1]
    cond = dict(cond, encoder_hidden_states=torch.randn(b, 6, dim, generator=g))
    mask = torch.arange(6).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)

    def dev(x):
        return x.to(device=device, dtype=dtype) if x.is_floating_point() else x.to(device)

    latents, t = dev(latents), dev(t)
    cond = {k: (dev(v) if torch.is_tensor(v) else v) for k, v in cond.items()}
    packing = {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in pk.TextPacking.from_mask(mask).as_dict().items()
    }
    cond[pk.CONDITIONING_KEY] = packing
    if kind == "qwen":
        cond["encoder_hidden_states_mask"] = mask.to(device)
    if route == "flash":
        assert db.install_turbo_attention("flash", configured_backend="flash")
        model.set_attention_backend("flash")
    try:
        varlen.VarlenBuildHook().apply(model, None)
        if ac:
            fsdp.apply_activation_checkpointing(model)
        target = torch.randn(latents.shape, generator=torch.Generator().manual_seed(5)).to(
            device=device, dtype=dtype
        )
        loss = F.mse_loss(model.predict(latents, t, cond).float(), target.float())
        loss.backward()
    finally:
        if route == "flash":
            varlen.uninstall_dispatch()
            db.uninstall_turbo_attention()
    grads = {
        n.replace("_checkpoint_wrapped_module.", ""): p.grad.float().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return loss.detach().float(), grads


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("kind", ["wan", "qwen"])
def test_flash_varlen_equals_masked_sdpa_forward_and_backward_with_ac(kind, deterministic, kernel_calls):
    ref_loss, ref = model_grads(kind, "sdpa", deterministic=deterministic)
    assert not kernel_calls, "the masked-SDPA reference ran the Primus-Turbo varlen kernel"
    loss, grads = model_grads(kind, "flash", deterministic=deterministic)
    assert kernel_calls, "the Primus-Turbo varlen kernel never ran: the flash route fell back to masked SDPA"
    assert set(kernel_calls) == {deterministic}
    torch.testing.assert_close(loss, ref_loss, rtol=2e-2, atol=1e-3)
    assert set(grads) == set(ref)
    for name, g in ref.items():
        rel = (grads[name] - g).norm() / g.norm().clamp_min(1e-6)
        assert (
            float(rel) < 0.1
        ), f"{name}: relative gradient difference {float(rel):.3f}"  # bf16, unvalidated bound
