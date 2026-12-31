###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_wan.patch_embed_linear`` / ``compile_head_tail`` (CPU, tiny Wan): the patchify linear against the
``Conv3d``, the forward copy against the installed diffusers forward in every key combination (a diffusers bump that
changes the forward fails here), the refusals, unchanged state-dict keys, default-off identity, the per-token timestep
fallback, and a fullgraph compile of the output head (no graph break)."""

import copy
import logging
import shutil

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from diffusers import WanTransformer3DModel  # noqa: E402
from torch import nn  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import ddp  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan import head_tail  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402

WAN = "primus_diffusion_wan"
CFG = dict(
    patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
    text_dim=16, freq_dim=16, ffn_dim=48, num_layers=3,
)  # fmt: skip
HAS_CXX = shutil.which("g++") is not None or shutil.which("c++") is not None


def wan(seed=0, **cfg):
    torch.manual_seed(seed)
    return PrimusWanTransformer(**{**CFG, **cfg})


def inputs(batch=2, frames=2, height=8, width=8):
    g = torch.Generator().manual_seed(1)
    return dict(
        hidden_states=torch.randn(batch, 4, frames, height, width, generator=g),
        timestep=torch.tensor([10.0, 500.0][:batch]),
        encoder_hidden_states=torch.randn(batch, 6, 16, generator=g),
        return_dict=False,
    )


def stock(model, **kw):
    """The installed diffusers forward, called on ``model`` whatever its instance ``forward`` is."""
    return WanTransformer3DModel.forward(model, **kw)[0]


def setup_keys(linear=False, compile_=False):
    options.load({WAN: {"patch_embed_linear": linear, "compile_head_tail": compile_}})


def installed(linear, compile_, seed=0, backend="eager"):
    setup_keys(linear, compile_)
    model = head_tail.install(wan(seed), {"backend": backend, "fullgraph": True, "mode": None})
    return model


# ---- the patchify linear ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("patch", [(1, 2, 2), (2, 2, 2), (1, 1, 1)])
def test_patchify_linear_equals_conv3d_fp32(patch):
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 8, kernel_size=patch, stride=patch)
    x = torch.randn(2, 4, 4, 8, 8)
    ref = conv(x).flatten(2).transpose(1, 2)
    out = head_tail.patchify_linear(conv, x)
    assert out.shape == ref.shape and out.is_contiguous()
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("patch", [(1, 2, 2), (2, 2, 2), (2, 3, 3)])
def test_patchify_linear_drops_the_remainder_like_conv3d(patch):
    """F / H / W that are not a multiple of the patch size: Conv3d drops the remainder, the linear must too."""
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 8, kernel_size=patch, stride=patch)
    x = torch.randn(2, 4, 5, 9, 11)
    ref = conv(x).flatten(2).transpose(1, 2)
    out = head_tail.patchify_linear(conv, x)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_patchify_linear_equals_conv3d_bf16_to_rounding():
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 8, kernel_size=(1, 2, 2), stride=(1, 2, 2)).bfloat16()
    x = torch.randn(2, 4, 2, 8, 8).bfloat16()
    ref = conv(x).flatten(2).transpose(1, 2)
    torch.testing.assert_close(head_tail.patchify_linear(conv, x), ref, atol=2e-2, rtol=2e-2)


def test_patchify_linear_gradients_match_conv3d():
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 8, kernel_size=(1, 2, 2), stride=(1, 2, 2))
    x = torch.randn(2, 4, 2, 8, 8, requires_grad=True)
    w = torch.randn(2, 32, 8)
    (conv(x).flatten(2).transpose(1, 2) * w).sum().backward()
    ref = (x.grad.clone(), conv.weight.grad.clone(), conv.bias.grad.clone())
    x.grad = None
    conv.zero_grad()
    (head_tail.patchify_linear(conv, x) * w).sum().backward()
    for got, want in zip((x.grad, conv.weight.grad, conv.bias.grad), ref):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kernel_size=(1, 2, 2), stride=(1, 1, 1)),
        dict(kernel_size=(1, 2, 2), stride=(1, 2, 2), padding=(0, 1, 0)),
        dict(kernel_size=(1, 2, 2), stride=(1, 2, 2), groups=2),
        dict(kernel_size=(1, 2, 2), stride=(1, 2, 2), dilation=(1, 2, 1)),
    ],
)
def test_conv_is_patchify_rejects_other_convolutions(kwargs):
    assert not head_tail.conv_is_patchify(nn.Conv3d(4, 8, **kwargs))
    assert head_tail.conv_is_patchify(nn.Conv3d(4, 8, kernel_size=(1, 2, 2), stride=(1, 2, 2)))


# ---- forward equivalence ----------------------------------------------------------------------------------------


def combos():
    out = [(False, False), (True, False), (False, True), (True, True)]
    return [pytest.param(lin, comp, id=f"linear={lin}-compile={comp}") for lin, comp in out]


@pytest.mark.parametrize("linear,compile_", combos())
def test_forward_equals_the_diffusers_forward(fresh_options, linear, compile_):
    """eager tail (backend eager keeps the compile call and the graph capture, no C++ compiler needed)."""
    model = installed(linear, compile_)
    ref = copy.deepcopy(model)
    del ref.forward  # the stock instance forward
    with torch.no_grad():
        got = model(**inputs())[0]
        want = stock(ref, **inputs())
    assert got.shape == want.shape == (2, 4, 2, 8, 8)
    if linear:
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)  # summation order only
    else:
        assert torch.equal(got, want)  # the same ops in the same order


@pytest.mark.parametrize("linear,compile_", combos())
def test_gradients_equal_the_diffusers_forward(fresh_options, linear, compile_):
    model = installed(linear, compile_)
    ref = copy.deepcopy(model)
    del ref.forward
    out = model(**inputs())[0]
    out.square().mean().backward()
    stock(ref, **inputs()).square().mean().backward()
    for (name, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=1e-4, msg=name)


@pytest.mark.skipif(not HAS_CXX, reason="the CPU inductor needs a C++ compiler")
@pytest.mark.parametrize("linear", [False, True])
def test_compiled_tail_with_inductor_equals_eager(fresh_options, linear):
    model = installed(linear, True, backend="inductor")
    ref = copy.deepcopy(model)
    del ref.forward
    with torch.no_grad():
        got = model(**inputs())[0]
        want = stock(ref, **inputs())
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_output_with_the_image_context_path_equals_stock(fresh_options):
    """encoder_hidden_states_image is None for T2V; the copy keeps the concat for I2V models (run it with an image)."""
    setup_keys(True, False)
    model = head_tail.install(wan(image_dim=16, added_kv_proj_dim=32))
    ref = copy.deepcopy(model)
    del ref.forward
    kw = inputs(batch=1)
    kw["encoder_hidden_states_image"] = torch.randn(1, 5, 16, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        torch.testing.assert_close(model(**kw)[0], stock(ref, **kw), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("linear,compile_", combos())
def test_gradient_checkpointing_branch_equals_stock(fresh_options, linear, compile_):
    model = installed(linear, compile_)
    model.enable_gradient_checkpointing()
    model.train()
    assert model.gradient_checkpointing
    ref = copy.deepcopy(model)
    del ref.forward
    out = model(**inputs())[0]
    out.square().mean().backward()
    stock(ref, **inputs()).square().mean().backward()
    for (name, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=1e-4, msg=name)


def test_forward_with_odd_latent_size_equals_stock(fresh_options):
    model = installed(True, False)
    ref = copy.deepcopy(model)
    del ref.forward
    kw = inputs(height=9, width=11)
    with torch.no_grad():
        got, want = model(**kw)[0], stock(ref, **kw)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_return_dict_matches(fresh_options):
    model = installed(True, False)
    kw = inputs()
    kw["return_dict"] = True
    with torch.no_grad():
        out = model(**kw)
    assert out.sample.shape == (2, 4, 2, 8, 8)


# ---- fallback, logging, identity ---------------------------------------------------------------------------------


def test_per_token_timestep_uses_the_stock_forward_and_logs_once(fresh_options, caplog):
    model = installed(True, True)
    ref = copy.deepcopy(model)
    del ref.forward
    kw = inputs()
    kw["timestep"] = torch.full((2, 32), 10.0)  # [B, S]: per token, S = image tokens (2 * 4 * 4)
    with caplog.at_level(logging.INFO), torch.no_grad():
        got = model(**kw)[0]
        model(**kw)
    want = stock(ref, **kw)
    assert torch.equal(got, want)
    assert sum("stock forward (per-token timestep)" in r.getMessage() for r in caplog.records) == 1


def test_the_first_forward_logs_which_path_ran(fresh_options, caplog):
    model = installed(True, False)
    with caplog.at_level(logging.INFO), torch.no_grad():
        model(**inputs())
        model(**inputs())
    paths = [r.getMessage() for r in caplog.records if "forward path: override" in r.getMessage()]
    assert len(paths) == 1 and "patch_embed_linear=true" in paths[0] and "compile_head_tail=false" in paths[0]


def test_state_dict_keys_and_values_unchanged(fresh_options):
    plain = wan()
    model = installed(True, True)
    assert list(model.state_dict()) == list(plain.state_dict())
    for k, v in plain.state_dict().items():
        assert torch.equal(model.state_dict()[k], v)
    assert model.patch_embedding.weight.shape == plain.patch_embedding.weight.shape  # still the Conv3d weight


def test_default_off_is_the_stock_forward(fresh_options):
    options.load({})
    assert not head_tail.enabled()
    assert not head_tail.HeadTailBuildHook().applies(wan(), None)
    model = wan()
    assert "forward" not in vars(model)
    assert type(model).forward is WanTransformer3DModel.forward
    setup_keys(False, False)  # explicitly false is off too
    assert not head_tail.HeadTailBuildHook().applies(model, None)


def test_install_is_idempotent_and_leaves_the_class_alone(fresh_options):
    model = installed(True, False)
    first = model.forward
    assert head_tail.install(model) is model and model.forward is first
    assert type(model).forward is WanTransformer3DModel.forward
    other = wan()
    assert "forward" not in vars(other)  # another instance is untouched


def test_installing_twice_or_over_a_foreign_instance_forward_is_refused(fresh_options):
    setup_keys(True, False)
    model = wan()
    model.forward = lambda *a, **k: None  # a diffusers hook (CP input split) would look like this
    with pytest.raises(ValueError, match="instance forward"):
        head_tail.install(model)


def test_the_hook_order_and_registration(fresh_options):
    from primus.backends.diffusion.diffusers.models import wan as wan_pkg  # noqa: F401

    assert (
        head_tail.HEAD_TAIL_HOOK_ORDER == 270
    )  # after quant 200, LoRA 250, CP 260; before AC 300 and FSDP 400
    points = ExtensionPoints()
    hook = head_tail.HeadTailBuildHook()
    points.add_model_build_hook(hook)
    assert [h.name for h in points.model_build_hooks] == ["wan_head_tail"]


def test_the_hook_installs_through_apply(fresh_options):
    setup_keys(True, False)
    model = head_tail.HeadTailBuildHook().apply(wan(), None)
    assert getattr(model.forward, head_tail._MARKER, False)


def test_the_hook_compiles_the_head_with_the_whole_compile_section(fresh_options, monkeypatch):
    """Every entry of ``CompileConfig.compile_kwargs()`` but ``dynamic`` reaches the compiled head: a config that has
    Inductor ``options`` (``primus_diffusion_compile.options``) must not lose them for the head while the blocks keep them.
    """
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    setup_keys(True, True)
    seen = {}
    monkeypatch.setattr(head_tail, "install", lambda model, compile_kwargs=None: seen.update(compile_kwargs))
    entries = {**CompileConfig.from_options().compile_kwargs(), "options": {"inplace_buffers": False}}
    monkeypatch.setattr(CompileConfig, "compile_kwargs", lambda self: dict(entries))
    head_tail.HeadTailBuildHook().apply(wan(), None)
    assert seen == {k: v for k, v in entries.items() if k != "dynamic"}
    assert seen["options"] == {"inplace_buffers": False}


# ---- refusals ---------------------------------------------------------------------------------------------------


def test_the_setup_refusals_are_rows_of_the_wan_key_table(fresh_options):
    """Context, tensor and pipeline parallelism and LoRA are refused by ``trainer.wan_key_refusals()`` (one case per key
    and axis in ``trainer/test_key_refusals.py``); this checks the head/tail keys are in it and name the key.
    """
    from primus.backends.diffusion.diffusers.trainer.trainer import (
        DiffusersTrainer,
        wan_key_refusals,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    rows = {row.key: row for row in wan_key_refusals()}
    for key in (head_tail.LINEAR_KEY, head_tail.COMPILE_KEY):
        assert rows[key].axes == ("sp_size", "tp_size", "pp_size") and rows[key].lora
    setup_keys(True, False)
    DiffusersTrainer._validate_run_options(_trainer_args(sp_size=1))
    for par, text in (
        ({"sp_size": 2}, "context parallelism"),
        ({"tp_size": 2}, "tensor parallelism"),
        ({"pp_size": 2}, "pipeline parallelism"),
    ):
        with pytest.raises(ValueError, match=rf"{head_tail.LINEAR_KEY} is not supported with {text}"):
            DiffusersTrainer._validate_run_options(_trainer_args(**par))
    setup_keys(False, True)
    with pytest.raises(ValueError, match=rf"{head_tail.COMPILE_KEY} is not supported with context"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=2))
    setup_keys(False, False)
    DiffusersTrainer._validate_run_options(
        _trainer_args(sp_size=2, tp_size=2)
    )  # off: not this feature's business


def test_refuses_lora(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    options.load({WAN: {"patch_embed_linear": True}, "primus_diffusion_lora": {"rank": 4}})
    with pytest.raises(ValueError, match="LoRA"):
        DiffusersTrainer._validate_run_options(_trainer_args(sp_size=1))
    with pytest.raises(ValueError, match="LoRA"):
        head_tail.HeadTailBuildHook().apply(wan(), None)
    setup_keys(True, False)  # rank unset: fine
    DiffusersTrainer._validate_run_options(_trainer_args(sp_size=1))
    from types import SimpleNamespace

    with pytest.raises(
        ValueError, match="LoRA"
    ):  # the engine's rank (not the option) is refused by the hook too
        head_tail.HeadTailBuildHook().apply(wan(), SimpleNamespace(lora=SimpleNamespace(rank=4)))


@pytest.mark.parametrize("sharding", ["ddp", "zero1"])
def test_refuses_compile_head_tail_under_replicated_sharding(fresh_options, sharding):
    options.load({WAN: {"compile_head_tail": True}})
    with pytest.raises(ValueError, match="not validated with compile"):
        head_tail.check_sharding(sharding, 8)
    head_tail.check_sharding(sharding, 1)  # a single process has no DDP wrapper
    head_tail.check_sharding("zero3", 8)
    head_tail.check_sharding("zero2", 8)
    options.load({WAN: {"patch_embed_linear": True}})
    head_tail.check_sharding(sharding, 8)  # the linear alone has no compile


@pytest.mark.parametrize("key", [head_tail.LINEAR_KEY, head_tail.COMPILE_KEY])
def test_refuses_either_head_tail_key_under_zero1_flat(fresh_options, key):
    """Under ``zero1_flat`` the weight all-gather is waited in a forward-pre-hook of the owning module: the linear form
    reads the patch embedding's weight without calling it, and the compiled head puts the hook in the traced region.
    """
    section, name = key.split(".")
    options.load({section: {name: True}})
    with pytest.raises(ValueError, match=rf"{key}: not supported with sharding zero1_flat"):
        head_tail.check_sharding("zero1_flat", 8)
    head_tail.check_sharding("zero1_flat", 1)  # a single process has no buckets
    head_tail.check_sharding("zero3", 8)
    head_tail.check_sharding("zero2", 8)
    options.load({section: {name: False}})
    head_tail.check_sharding("zero1_flat", 8)  # off: not this feature's business


def test_names_both_keys_when_both_are_on_under_zero1_flat(fresh_options):
    options.load({WAN: {"patch_embed_linear": True, "compile_head_tail": True}})
    with pytest.raises(ValueError) as e:
        head_tail.check_sharding("zero1_flat", 2)
    assert head_tail.LINEAR_KEY in str(e.value) and head_tail.COMPILE_KEY in str(e.value)


@pytest.mark.skipif(
    "zero1_flat" not in ddp.SHARDINGS, reason="sharding zero1_flat is added by another branch of the series"
)
@pytest.mark.parametrize("name", ["patch_embed_linear", "compile_head_tail"])
def test_the_trainer_refuses_either_head_tail_key_under_zero1_flat(fresh_options, name):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({WAN: {name: True}, "primus_diffusion_parallel": {"sharding": "zero1_flat"}})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer.module_world_size = 8
    args = type("A", (), {"sections": {"parallelism": {}}})()
    with pytest.raises(ValueError, match="not supported with sharding zero1_flat"):
        trainer._validate_sharding(args)


def test_the_trainer_refuses_compile_head_tail_under_ddp(fresh_options):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    options.load({WAN: {"compile_head_tail": True}, "primus_diffusion_parallel": {"sharding": "ddp"}})
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer.module_world_size = 8
    args = type("A", (), {"sections": {"parallelism": {}}})()
    with pytest.raises(ValueError, match="not validated with compile"):
        trainer._validate_sharding(args)


def test_compile_head_tail_warns_once_about_the_shared_recompile_budget(fresh_options, caplog, monkeypatch):
    monkeypatch.setattr(head_tail, "_warned", False)
    with caplog.at_level(logging.WARNING):
        installed(False, True)
        installed(False, True, seed=1)
    assert sum("recompile budget" in r.getMessage() for r in caplog.records) == 1


def test_refuses_the_hook_under_a_cp_mesh(fresh_options, monkeypatch):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.distributed import state

    setup_keys(True, False)
    monkeypatch.setattr(state, "get_parallel_mesh", lambda: SimpleNamespace(dims=SimpleNamespace(cp=2)))
    with pytest.raises(ValueError, match="context parallelism"):
        head_tail.HeadTailBuildHook().apply(wan(), None)


class QuantLinear(nn.Linear):
    """Stands in for a quantized (fp8 / mx) swap of ``proj_out``."""


def test_the_pinned_forward_digest_is_the_one_of_the_installed_diffusers():
    """The copy in ``build_forward`` stands in for diffusers' forward only while that is the code it was written
    against: the digest in ``head_tail`` is the installed one (the pin), so a bump that edits the forward fails here.
    """
    from primus.backends.diffusion.diffusers.models import pinned_source

    assert pinned_source.digest(WanTransformer3DModel.forward.__wrapped__) == head_tail.FORWARD_DIGEST


def test_a_changed_or_wrapped_diffusers_forward_is_refused_at_install(fresh_options):
    import functools

    setup_keys(True, False)
    head_tail.check_forward(wan())  # the installed forward matches

    class Changed(PrimusWanTransformer):
        def forward(self, *args, **kwargs):  # another code than the one build_forward copies
            return super().forward(*args, **kwargs)

    with pytest.raises(
        ValueError, match=r"patch_embed_linear re-implements .*WanTransformer3DModel\.forward"
    ):
        head_tail.install(Changed(**CFG))

    class Wrapped(PrimusWanTransformer):
        pass

    inner = PrimusWanTransformer.forward  # diffusers' decorated forward, wrapped once more by another patch

    @functools.wraps(inner)
    def wrapper(self, *args, **kwargs):
        return inner(self, *args, **kwargs)

    Wrapped.forward = wrapper
    with pytest.raises(ValueError, match="turn patch_embed_linear off|Turn patch_embed_linear off"):
        head_tail.install(Wrapped(**CFG))
    setup_keys(False, True)  # the message names the key that is on
    with pytest.raises(ValueError, match="compile_head_tail re-implements"):
        head_tail.install(Wrapped(**CFG))


def test_refuses_a_quantized_proj_out(fresh_options):
    setup_keys(False, True)
    model = wan()
    model.proj_out = QuantLinear(model.proj_out.in_features, model.proj_out.out_features)
    with pytest.raises(ValueError, match="proj_out is QuantLinear"):
        head_tail.install(model)


def test_refuses_a_wrapped_patch_embedding(fresh_options):
    setup_keys(True, False)
    model = wan()

    class Wrapped(nn.Conv3d):
        pass

    c = model.patch_embedding
    model.patch_embedding = Wrapped(4, c.out_channels, kernel_size=c.kernel_size, stride=c.stride)
    with pytest.raises(ValueError, match="patch_embedding is Wrapped"):
        head_tail.install(model)


def test_refuses_an_overlapping_patch_embedding_for_the_linear_only(fresh_options):
    model = wan()
    c = model.patch_embedding
    model.patch_embedding = nn.Conv3d(4, c.out_channels, kernel_size=(1, 2, 2), stride=(1, 1, 1))
    setup_keys(True, False)
    with pytest.raises(ValueError, match="non-overlapping"):
        head_tail.install(model)


def test_refuses_a_dtensor_weight(fresh_options, monkeypatch):
    setup_keys(False, True)
    model = wan()
    monkeypatch.setattr(head_tail, "_is_dtensor", lambda t: t is model.proj_out.weight)
    with pytest.raises(ValueError, match="proj_out is Linear"):
        head_tail.install(model)


def test_refuses_a_model_that_is_not_wan(fresh_options):
    setup_keys(True, False)
    with pytest.raises(ValueError, match="has no patch_embedding"):
        head_tail.install(nn.Linear(2, 2))


# ---- graph break ------------------------------------------------------------------------------------------------


def test_the_tail_compiles_fullgraph_without_a_graph_break(fresh_options):
    """fullgraph=True raises on any break; the eager backend needs no C++ compiler. Also checks no recompile on a
    second call with the same shapes (dynamic False, one graph)."""
    import torch._dynamo as dynamo

    model = wan()
    batch, frames, h, w = 2, 2, 4, 4
    hidden = torch.randn(
        batch, frames * h * w, model.config.num_attention_heads * model.config.attention_head_dim
    )
    temb = torch.randn(batch, hidden.shape[-1])
    args = (batch, frames, h, w, 1, 2, 2)
    dynamo.reset()
    explain = dynamo.explain(head_tail.tail)(model, hidden, temb, *args)
    assert explain.graph_break_count == 0 and explain.graph_count == 1
    dynamo.reset()
    compiled = torch.compile(head_tail.tail, backend="eager", fullgraph=True, dynamic=False)
    out = compiled(model, hidden, temb, *args)
    torch.testing.assert_close(out, head_tail.tail(model, hidden, temb, *args))
    counters_before = dict(dynamo.utils.counters["stats"])
    compiled(model, hidden, temb, *args)
    assert dynamo.utils.counters["stats"].get("unique_graphs") == counters_before.get("unique_graphs")
    dynamo.reset()


def test_install_compiles_with_fullgraph_dynamic_false(fresh_options, monkeypatch):
    seen = {}
    real = torch.compile

    def spy(fn, **kwargs):
        seen.update(kwargs)
        return real(fn, **kwargs)

    monkeypatch.setattr(torch, "compile", spy)
    installed(False, True)
    assert seen["fullgraph"] is True and seen["dynamic"] is False and seen["backend"] == "eager"
