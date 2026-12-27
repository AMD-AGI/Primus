###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_output_layer``: what the option refuses, what its patch rebinds and restores, and
(on a GPU with Primus-Turbo) that the output layer's forward runs gemm_fp8 and its logits and
gradients stay close to BF16.

The patch module is loaded by path (importing the patches package imports every patch module).
"""
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PATCHES = os.path.join(
    HERE,
    "..",
    "..",
    "..",
    "..",
    "primus",
    "backends",
    "megatron",
    "patches",
    "turbo",
    "fp8_output_layer_patches.py",
)
GOOD = dict(
    turbo_fp8_output_layer=True,
    enable_primus_turbo=True,
    fp8="hybrid",
    fp8_recipe="tensorwise",
    tensor_model_parallel_size=1,
    untie_embeddings_and_output_weights=True,
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("fp8_output_layer_patches_under_test", PATCHES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def args(**changes):
    return types.SimpleNamespace(**{**GOOD, **changes})


def test_the_supported_configuration_is_accepted(mod, monkeypatch):
    monkeypatch.delenv("FUSED_LINEAR_CE", raising=False)
    mod.validate_turbo_fp8_output_layer(args())
    mod.validate_turbo_fp8_output_layer(args(model_type="gpt"))
    mod.validate_turbo_fp8_output_layer(args(model_type=object()))  # Megatron's ModelType enum, later
    # off: nothing is checked
    mod.validate_turbo_fp8_output_layer(types.SimpleNamespace(turbo_fp8_output_layer=False))


@pytest.mark.parametrize(
    "change, word",
    [
        (dict(enable_primus_turbo=False), "enable_primus_turbo"),
        (dict(tensor_model_parallel_size=2), "tensor parallel size 1"),
        (dict(untie_embeddings_and_output_weights=False), "untie_embeddings_and_output_weights"),
        (dict(defer_output_wgrad_compute=True), "defer_output_wgrad_compute"),
        (dict(fp8_output_proj=True), "fp8_output_proj"),
        (dict(fp8_output_proj_tensorwise=True), "fp8_output_proj_tensorwise"),
        (dict(defer_embedding_wgrad_compute=True), "defer_embedding_wgrad_compute"),
        (dict(enable_fused_linear_ce=True), "fused linear cross-entropy"),
        (dict(fp8=None), "fp8 "),
        (dict(fp8_recipe="delayed"), "fp8_recipe: tensorwise"),
        (dict(fp8_recipe="blockwise"), "fp8_recipe: tensorwise"),
        (dict(model_type="deepseek_v4"), "model_type: gpt"),
        (dict(first_last_layers_bf16=True), "first_last_layers_bf16"),
        (dict(mtp_num_layers=1, mtp_detach_heads=True), "multi-token prediction"),
        (dict(patch_zero_bubble=True, enable_zero_bubble=True), "zero-bubble"),
        (dict(patch_primus_pipeline=True, pp_algorithm="zbv-formatted"), "zero-bubble"),
    ],
)
def test_unsupported_configurations_are_refused(mod, change, word):
    with pytest.raises(ValueError, match=word):
        mod.validate_turbo_fp8_output_layer(args(**change))


def test_fwd_only_implies_the_fp8_output_layer_and_its_refusals(mod):
    fwd_only = dict(turbo_fp8_output_layer=False, turbo_fp8_output_layer_fwd_only=True)
    assert mod.enabled(args(**fwd_only)) and mod.enabled(args(turbo_fp8_output_layer_fwd_only=True))
    assert not mod.enabled(args(turbo_fp8_output_layer=False))
    mod.validate_turbo_fp8_output_layer(args(**fwd_only))
    with pytest.raises(ValueError, match="untie_embeddings_and_output_weights"):
        mod.validate_turbo_fp8_output_layer(args(untie_embeddings_and_output_weights=False, **fwd_only))


def test_fwd_only_installs_the_turbo_output_layer(mod, monkeypatch):
    gpt_model, turbo = _fake_modules(monkeypatch)
    monkeypatch.setattr(mod, "get_args", lambda ctx: ctx)
    on = args(turbo_fp8_output_layer=False, turbo_fp8_output_layer_fwd_only=True)
    assert mod._needs_patch(on)
    _patch_function(mod)(on)
    assert gpt_model.TELMHeadColumnParallelLinear is turbo.PrimusTurboOutputLayer
    _patch_function(mod)(args(turbo_fp8_output_layer=False))
    assert gpt_model.TELMHeadColumnParallelLinear is not turbo.PrimusTurboOutputLayer


def test_fwd_only_is_declared_off_by_default():
    import yaml

    path = os.path.join(
        HERE, "..", "..", "..", "..", "primus", "configs", "modules", "megatron", "primus_turbo.yaml"
    )
    with open(path) as f:
        assert yaml.safe_load(f)["turbo_fp8_output_layer_fwd_only"] is False


def _fake_modules(monkeypatch):
    gpt_model = types.ModuleType("megatron.core.models.gpt.gpt_model")
    gpt_model.TELMHeadColumnParallelLinear = object()
    gpt_model.is_mxfp8_output_proj_active = lambda config: False
    gpt_pkg = types.ModuleType("megatron.core.models.gpt")
    gpt_pkg.gpt_model = gpt_model
    turbo = types.ModuleType("primus.backends.megatron.core.extensions.primus_turbo")
    turbo.PrimusTurboOutputLayer = type("PrimusTurboOutputLayer", (), {})
    for name, module in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.core", types.ModuleType("megatron.core")),
        ("megatron.core.models", types.ModuleType("megatron.core.models")),
        ("megatron.core.models.gpt", gpt_pkg),
        ("megatron.core.models.gpt.gpt_model", gpt_model),
        ("primus.backends.megatron.core.extensions.primus_turbo", turbo),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return gpt_model, turbo


def _patch_function(mod):
    return getattr(mod.patch_turbo_fp8_output_layer, "__wrapped__", mod.patch_turbo_fp8_output_layer)


def test_the_patch_makes_gpt_model_build_the_turbo_output_layer(mod, monkeypatch):
    gpt_model, turbo = _fake_modules(monkeypatch)
    original_head, original_pred = (
        gpt_model.TELMHeadColumnParallelLinear,
        gpt_model.is_mxfp8_output_proj_active,
    )
    monkeypatch.setattr(mod, "get_args", lambda ctx: ctx)
    assert mod._needs_patch(args()) and not mod._needs_patch(args(turbo_fp8_output_layer=False))
    _patch_function(mod)(args())
    assert gpt_model.TELMHeadColumnParallelLinear is turbo.PrimusTurboOutputLayer
    assert gpt_model.is_mxfp8_output_proj_active(object()) is True
    _patch_function(mod)(args())  # a second training: the originals kept are still Megatron's
    # A later training of the same process with the option off gets GPTModel's own names back.
    assert mod._needs_patch(args(turbo_fp8_output_layer=False))
    _patch_function(mod)(args(turbo_fp8_output_layer=False))
    assert gpt_model.TELMHeadColumnParallelLinear is original_head
    assert gpt_model.is_mxfp8_output_proj_active is original_pred
    assert not mod._needs_patch(args(turbo_fp8_output_layer=False))


def test_a_megatron_without_the_two_names_stops_the_run(mod, monkeypatch):
    gpt_model, _ = _fake_modules(monkeypatch)
    del gpt_model.is_mxfp8_output_proj_active
    monkeypatch.setattr(mod, "get_args", lambda ctx: args())
    with pytest.raises(SystemExit, match="is_mxfp8_output_proj_active"):
        _patch_function(mod)(None)
    assert not hasattr(gpt_model, "_primus_turbo_fp8_output_layer_originals")


def test_validate_args_on_rocm_runs_the_refusals():
    validation = pytest.importorskip("primus.backends.megatron.patches.args.rocm_arg_validation")
    source = open(validation.__file__).read()
    assert "validate_turbo_fp8_output_layer(args)" in source


def test_a_refused_configuration_stops_the_run_and_patches_nothing(mod, monkeypatch):
    gpt_model, _ = _fake_modules(monkeypatch)
    before = gpt_model.TELMHeadColumnParallelLinear
    monkeypatch.setattr(mod, "get_args", lambda ctx: args(defer_output_wgrad_compute=True))
    with pytest.raises(SystemExit, match="defer_output_wgrad_compute") as err:
        _patch_function(mod)(None)
    assert isinstance(err.value.__cause__, ValueError)
    assert gpt_model.TELMHeadColumnParallelLinear is before


def test_the_option_is_declared_off_by_default():
    import yaml

    path = os.path.join(
        HERE, "..", "..", "..", "..", "primus", "configs", "modules", "megatron", "primus_turbo.yaml"
    )
    with open(path) as f:
        assert yaml.safe_load(f)["turbo_fp8_output_layer"] is False


def test_gpt_model_still_picks_its_output_layer_by_the_two_rebound_names():
    """The patch relies on GPTModel.__init__ choosing ``TELMHeadColumnParallelLinear if
    is_mxfp8_output_proj_active(config) else ...`` by those module-level names."""
    path = os.path.join(
        HERE,
        "..",
        "..",
        "..",
        "..",
        "third_party",
        "Megatron-LM",
        "megatron",
        "core",
        "models",
        "gpt",
        "gpt_model.py",
    )
    if not os.path.exists(path):
        pytest.skip("Megatron-LM submodule not checked out")
    source = open(path).read()
    assert "TELMHeadColumnParallelLinear\n                if is_mxfp8_output_proj_active(config)" in source


def _have_turbo_gpu():
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        import primus_turbo.pytorch  # noqa: F401
        import transformer_engine  # noqa: F401
    except Exception:
        return False
    return True


def _gpu_setup(micro_batches, monkeypatch, **extra_args):
    """One-GPU Megatron state for the layer tests; returns the primus_turbo module and TransformerConfig."""
    import torch
    from megatron.core import parallel_state as ps
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )
    from megatron.core.tensor_parallel import random as tp_random
    from megatron.core.transformer.transformer_config import TransformerConfig

    import primus.backends.megatron.core.extensions.primus_turbo as pt

    if not torch.distributed.is_initialized():
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        torch.distributed.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0
        )
    if not ps.model_parallel_is_initialized():
        ps.initialize_model_parallel(1, 1)
    tp_random.initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    tp_random.model_parallel_cuda_manual_seed(1234)
    destroy_num_microbatches_calculator()
    init_num_microbatches_calculator(0, None, micro_batches, 1, 1)
    import megatron.training.global_vars as global_vars

    monkeypatch.setattr(
        global_vars,
        "_GLOBAL_ARGS",
        types.SimpleNamespace(
            offload=False,
            offload_ops=[],
            patch_primus_pipeline=False,
            pp_algorithm=None,
            patch_zero_bubble=False,
            enable_zero_bubble=False,
            turbo_gemm_backend="default",
            **extra_args,
        ),
    )

    return pt, TransformerConfig


@pytest.mark.skipif(not _have_turbo_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
@pytest.mark.parametrize("micro_batches", [1, 3])
def test_output_layer_runs_gemm_fp8_and_stays_close_to_bf16(micro_batches, monkeypatch):
    import torch
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
    )

    pt, TransformerConfig = _gpu_setup(micro_batches, monkeypatch)

    hidden, vocab, tokens = 2880, 8192, 1024
    config = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=8,
        fp8="hybrid",
        fp8_recipe="tensorwise",
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    layer = pt.PrimusTurboOutputLayer(
        hidden,
        vocab,
        config=config,
        init_method=lambda w: torch.nn.init.normal_(w, std=0.02),
        bias=False,
        skip_bias_add=False,
        gather_output=False,
        skip_weight_param_allocation=False,
        embedding_activation_buffer=None,
        grad_output_buffer=None,
    ).cuda()
    weight = layer.weight
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    weight.grad_added_to_main_grad = False

    calls = []
    real = pt.primus_turbo_torch.ops.gemm_fp8
    monkeypatch.setattr(
        pt.primus_turbo_torch.ops, "gemm_fp8", lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    )

    torch.manual_seed(0)
    xs = [
        torch.randn(tokens // 2, 2, hidden, device="cuda", dtype=torch.bfloat16) for _ in range(micro_batches)
    ]
    gs = [
        torch.randn(tokens // 2, 2, vocab, device="cuda", dtype=torch.bfloat16) * 1e-3
        for _ in range(micro_batches)
    ]

    layer.is_first_microbatch = True
    dgrads, outs = [], []
    for x, g in zip(xs, gs):
        x = x.clone().requires_grad_()
        out, bias = layer(x)
        assert bias is None and out.dtype == torch.bfloat16 and out.shape == (tokens // 2, 2, vocab)
        out.backward(g)
        outs.append(out.detach())
        dgrads.append(x.grad)
    assert len(calls) == micro_batches  # one forward call per micro-batch; its autograd does dgrad and wgrad

    wgrad = weight.main_grad.clone()
    if not weight.grad_added_to_main_grad:
        # single micro-batch path: the wgrad lands in .grad and the DDP hook adds it; with several, the
        # layer adds it into main_grad and leaves a dummy in .grad that the hook skips
        wgrad += weight.grad.float()
    w = weight.detach().float()

    def rel(a, b):
        return ((a.float() - b).norm() / b.norm()).item()

    for x, g, out, dx in zip(xs, gs, outs, dgrads):
        assert rel(out, x.float() @ w.t()) < 0.08
        assert rel(dx, g.float() @ w) < 0.08
    ref_wgrad = sum(g.float().reshape(-1, vocab).t() @ x.float().reshape(-1, hidden) for x, g in zip(xs, gs))
    assert rel(wgrad, ref_wgrad) < 0.08
    destroy_num_microbatches_calculator()


@pytest.mark.skipif(not _have_turbo_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
@pytest.mark.parametrize("micro_batches", [1, 3])
@pytest.mark.parametrize("fusion", [False, True])
def test_fwd_only_logits_are_fp8_layers_and_gradients_are_bf16_layers_bitwise(
    micro_batches, fusion, monkeypatch
):
    """turbo_fp8_output_layer_fwd_only: logits equal to turbo_fp8_output_layer's, input and weight
    gradients equal to Megatron's BF16 ColumnParallelLinear's for the same incoming gradient, bit for bit."""
    import torch
    from megatron.core import tensor_parallel
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
    )

    if fusion:
        pytest.importorskip("fused_weight_gradient_mlp_cuda")
    hidden, vocab, tokens = 2880, 8192, 1024

    def build(fwd_only, bf16=False):
        pt, TransformerConfig = _gpu_setup(
            micro_batches, monkeypatch, turbo_fp8_output_layer_fwd_only=fwd_only
        )
        config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden,
            num_attention_heads=8,
            fp8="hybrid",
            fp8_recipe="tensorwise",
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=fusion,
        )
        kw = dict(config=config, init_method=lambda w: torch.nn.init.normal_(w, std=0.02), bias=False)
        kw.update(skip_bias_add=False, gather_output=False)
        layer = (tensor_parallel.ColumnParallelLinear if bf16 else pt.PrimusTurboOutputLayer)(
            hidden, vocab, **kw
        )
        layer = layer.cuda()
        assert bf16 or layer.fp8_forward_only is fwd_only
        return layer

    layers = {"fp8": build(False), "split": build(True), "bf16": build(False, bf16=True)}
    with torch.no_grad():
        for layer in layers.values():
            layer.weight.copy_(layers["fp8"].weight)
    for layer in layers.values():
        layer.weight.main_grad = torch.zeros(layer.weight.shape, device="cuda", dtype=torch.float32)
        layer.weight.grad_added_to_main_grad = False
        layer.is_first_microbatch = True

    torch.manual_seed(0)
    xs = [
        torch.randn(tokens // 2, 2, hidden, device="cuda", dtype=torch.bfloat16) for _ in range(micro_batches)
    ]
    gs = [
        torch.randn(tokens // 2, 2, vocab, device="cuda", dtype=torch.bfloat16) * 1e-3
        for _ in range(micro_batches)
    ]
    got = {name: {"out": [], "dx": []} for name in layers}
    for name, layer in layers.items():
        for x, g in zip(xs, gs):
            x = x.clone().requires_grad_()
            out, bias = layer(x)
            assert bias is None and out.shape == (tokens // 2, 2, vocab) and out.dtype == torch.bfloat16
            out.backward(g)
            got[name]["out"].append(out.detach())
            got[name]["dx"].append(x.grad)
        w = layer.weight
        got[name]["wgrad"] = w.main_grad.clone() if fusion else w.grad.clone()

    def same(a, b):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

    for i in range(micro_batches):
        assert same(got["split"]["out"][i], got["fp8"]["out"][i]), f"logits differ, micro-batch {i}"
        assert same(got["split"]["dx"][i], got["bf16"]["dx"][i]), f"dgrad differs, micro-batch {i}"
    assert same(got["split"]["wgrad"], got["bf16"]["wgrad"])
    assert not same(got["split"]["out"][0], got["bf16"]["out"][0])  # the forward is FP8
    destroy_num_microbatches_calculator()


def test_bwd_rowwise_requires_fwd_only(mod):
    mod.validate_turbo_fp8_output_layer(
        args(turbo_fp8_output_layer_fwd_only=True, turbo_fp8_output_layer_bwd_rowwise=True)
    )
    with pytest.raises(ValueError, match="requires turbo_fp8_output_layer_fwd_only"):
        mod.validate_turbo_fp8_output_layer(args(turbo_fp8_output_layer_bwd_rowwise=True))


def test_bwd_rowwise_is_declared_off_by_default():
    import yaml

    path = os.path.join(
        HERE, "..", "..", "..", "..", "primus", "configs", "modules", "megatron", "primus_turbo.yaml"
    )
    with open(path) as f:
        assert yaml.safe_load(f)["turbo_fp8_output_layer_bwd_rowwise"] is False


@pytest.mark.skipif(not _have_turbo_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
@pytest.mark.parametrize("micro_batches", [1, 3])
@pytest.mark.parametrize("fusion", [False, True])
def test_bwd_rowwise_keeps_logits_and_wgrad_bitwise_and_dgrad_close(micro_batches, fusion, monkeypatch):
    """turbo_fp8_output_layer_bwd_rowwise: logits and weight gradient equal to fwd_only's bit for bit;
    the input gradient on the rowwise FP8 GEMM, close to FP32 and no further than the tensorwise one."""
    import torch
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
    )

    if fusion:
        pytest.importorskip("fused_weight_gradient_mlp_cuda")
    hidden, vocab, tokens = 2880, 8192, 1024

    def build(rowwise):
        pt, TransformerConfig = _gpu_setup(
            micro_batches,
            monkeypatch,
            turbo_fp8_output_layer_fwd_only=True,
            turbo_fp8_output_layer_bwd_rowwise=rowwise,
        )
        config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden,
            num_attention_heads=8,
            fp8="hybrid",
            fp8_recipe="tensorwise",
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=fusion,
        )
        layer = pt.PrimusTurboOutputLayer(
            hidden,
            vocab,
            config=config,
            init_method=lambda w: torch.nn.init.normal_(w, std=0.02),
            bias=False,
            skip_bias_add=False,
            gather_output=False,
        ).cuda()
        assert layer.fp8_bwd_rowwise is rowwise
        return layer

    layers = {"split": build(False), "rowwise": build(True)}
    with torch.no_grad():
        layers["rowwise"].weight.copy_(layers["split"].weight)
    for layer in layers.values():
        layer.weight.main_grad = torch.zeros(layer.weight.shape, device="cuda", dtype=torch.float32)
        layer.weight.grad_added_to_main_grad = False
        layer.is_first_microbatch = True

    torch.manual_seed(0)
    xs = [
        torch.randn(tokens // 2, 2, hidden, device="cuda", dtype=torch.bfloat16) for _ in range(micro_batches)
    ]
    gs = []
    for _ in range(micro_batches):
        p = torch.softmax(torch.randn(tokens, vocab, device="cuda") * 2, dim=-1)
        p[torch.arange(tokens), torch.randint(0, vocab, (tokens,), device="cuda")] -= 1
        gs.append((p / tokens).bfloat16().view(tokens // 2, 2, vocab))
    got = {name: {"out": [], "dx": []} for name in layers}
    for name, layer in layers.items():
        for x, g in zip(xs, gs):
            x = x.clone().requires_grad_()
            out, bias = layer(x)
            assert bias is None and out.dtype == torch.bfloat16
            out.backward(g)
            got[name]["out"].append(out.detach())
            got[name]["dx"].append(x.grad)
        w = layer.weight
        got[name]["wgrad"] = w.main_grad.clone() if fusion else w.grad.clone()

    def same(a, b):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

    w = layers["split"].weight.detach().float()
    for i in range(micro_batches):
        assert same(got["rowwise"]["out"][i], got["split"]["out"][i]), f"logits differ, micro-batch {i}"
        ref = gs[i].float().reshape(tokens, vocab) @ w
        dx = got["rowwise"]["dx"][i].float().reshape(tokens, hidden)
        assert dx.shape == ref.shape and torch.isfinite(dx).all()
        # rowwise e4m3 with a per-column weight scale: ~2.7 % (the weight's e4m3 rounding); tensorwise e5m2 ~5 %
        assert ((dx - ref).norm() / ref.norm()).item() < 0.04
    assert same(got["rowwise"]["wgrad"], got["split"]["wgrad"])
    assert not same(got["rowwise"]["dx"][0], got["split"]["dx"][0])  # the dgrad is FP8
    destroy_num_microbatches_calculator()


def test_bwd_impl_values_are_checked(mod):
    on = dict(turbo_fp8_output_layer_fwd_only=True, turbo_fp8_output_layer_bwd_rowwise=True)
    for impl in ("turbo_ck", "hipblaslt_topout", "dgrad_hipblaslt_topout"):
        mod.validate_turbo_fp8_output_layer(args(turbo_fp8_output_layer_bwd_impl=impl, **on))
    with pytest.raises(ValueError, match="turbo_fp8_output_layer_bwd_impl"):
        mod.validate_turbo_fp8_output_layer(args(turbo_fp8_output_layer_bwd_impl="ck", **on))


def _e4m3(x):
    """x rounded to e4m3 (saturating at 448, round to nearest even) and back, in FP32."""
    import torch

    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def _hipblaslt_topout_emulated(gs, xs, weight):
    """dX of each micro-batch and dW summed, in FP64, from the operands the hipBLASLt top-out path quantizes and in
    the same way, written from its specification and independent of its kernels: each row of the logits gradient
    in e4m3 with one scale per row, its largest-magnitude entry taken out and added back exactly; the weight in
    e4m3 with one scale per column of H (the dgrad); x times the row's scale_inv, in e4m3 with one scale per
    column of H (the wgrad)."""
    import torch

    def per(amax):  # fp8_max / amax, one float32 division; 1 where the amax is 0
        return torch.where(amax > 0, torch.full_like(amax, 448.0) / amax, torch.ones_like(amax))

    w = weight.detach().float()
    sw = per(w.abs().amax(0))
    wq = (_e4m3(w * sw) / sw).double()
    dxs, dw = [], torch.zeros(w.shape, dtype=torch.float64, device=w.device)
    for g, x in zip(gs, xs):
        g = g.float().reshape(-1, w.shape[0])
        x = x.float().reshape(-1, w.shape[1])
        idx = g.abs().argmax(1, keepdim=True)
        val = g.gather(1, idx).double()
        rest = g.scatter(1, idx, 0.0)
        s = per(rest.abs().amax(1))
        q = _e4m3(rest * s[:, None]).double()
        si = 1.0 / s
        dxs.append(q * si.double()[:, None] @ wq + val * w.double()[idx[:, 0]])
        xr = x * si[:, None]
        c = per(xr.abs().amax(0))
        dw += q.t() @ (_e4m3(xr * c).double() / c.double())
        dw.index_add_(0, idx[:, 0], val * x.double())
    return dxs, dw


@pytest.mark.skipif(not _have_turbo_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
@pytest.mark.parametrize("impl", ["hipblaslt_topout", "dgrad_hipblaslt_topout"])
@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("sigma", [0.5, 3.0])
def test_bwd_hipblaslt_topout_is_its_fp8_arithmetic(impl, fusion, sigma, monkeypatch):
    """turbo_fp8_output_layer_bwd_impl on hipBLASLt: logits equal to turbo_fp8_output_layer_fwd_only's bit for bit;
    dX and dW equal to the same FP8 quantization computed in FP64 (``_hipblaslt_topout_emulated``) up to one BF16
    output rounding, which the BF16 backward's own error against FP32 measures; and so their error against FP32 is
    the FP8 operands' rounding plus that. (dW bitwise turbo_fp8_output_layer_fwd_only's when only the dgrad is FP8.)

    The bound is the format's: e4m3 keeps 3 mantissa bits to BF16's 7, so the FP8 error is not a fixed multiple of
    the BF16 one; it grows with the share of the gradient that is not the taken-out label entry (sigma 3.0, a
    sharper softmax, puts more of it in the quantized rest than sigma 0.5).
    """
    import torch
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
    )

    if fusion:
        pytest.importorskip("fused_weight_gradient_mlp_cuda")
    hidden, vocab, tokens, micro_batches = 2880, 8192, 1024, 2

    def build(extra):
        pt, TransformerConfig = _gpu_setup(
            micro_batches, monkeypatch, turbo_fp8_output_layer_fwd_only=True, **extra
        )
        config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden,
            num_attention_heads=8,
            fp8="hybrid",
            fp8_recipe="tensorwise",
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=fusion,
        )
        return pt.PrimusTurboOutputLayer(
            hidden,
            vocab,
            config=config,
            init_method=lambda w: torch.nn.init.normal_(w, std=0.02),
            bias=False,
            skip_bias_add=False,
            gather_output=False,
        ).cuda()

    layers = {
        "bf16_bwd": build({}),
        "fp8": build(dict(turbo_fp8_output_layer_bwd_rowwise=True, turbo_fp8_output_layer_bwd_impl=impl)),
    }
    with torch.no_grad():
        layers["fp8"].weight.copy_(layers["bf16_bwd"].weight)
    torch.manual_seed(0)
    xs = [
        torch.randn(tokens // 2, 2, hidden, device="cuda", dtype=torch.bfloat16) for _ in range(micro_batches)
    ]
    gs, gs32 = [], []  # the FP32 softmax - onehot is the reference's; the layers get its BF16 rounding
    for _ in range(micro_batches):
        p = torch.softmax(torch.randn(tokens, vocab, device="cuda") * sigma, dim=-1)
        p[torch.arange(tokens), torch.randint(0, vocab, (tokens,), device="cuda")] -= 1
        gs32.append(p / tokens)
        gs.append((p / tokens).bfloat16().view(tokens // 2, 2, vocab))
    got = {}
    for name, layer in layers.items():
        layer.weight.main_grad = torch.zeros(layer.weight.shape, device="cuda", dtype=torch.float32)
        layer.weight.grad_added_to_main_grad = False
        layer.is_first_microbatch = True
        outs, dxs = [], []
        for x, g in zip(xs, gs):
            x = x.clone().requires_grad_()
            out, _ = layer(x)
            out.backward(g)
            layer.is_first_microbatch = False
            outs.append(out.detach())
            dxs.append(x.grad.float().reshape(tokens, hidden))
        w = layer.weight
        got[name] = (outs, dxs, (w.main_grad if fusion else w.grad).float().clone())

    def same(a, b):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

    def rel(a, ref):
        return ((a.double() - ref.double()).norm() / ref.double().norm()).item()

    w = layers["bf16_bwd"].weight.detach().float()
    emu_dx, emu_dw = _hipblaslt_topout_emulated(gs, xs, layers["fp8"].weight)
    ref_dw = sum(g.t() @ x.float().reshape(tokens, hidden) for x, g in zip(xs, gs32))
    for i in range(micro_batches):
        assert same(got["fp8"][0][i], got["bf16_bwd"][0][i])
        ref_dx = gs32[i] @ w
        rounding = rel(got["bf16_bwd"][1][i], ref_dx)  # one BF16 gradient and output rounding
        assert rel(got["fp8"][1][i], emu_dx[i]) <= 2 * rounding, (rel(got["fp8"][1][i], emu_dx[i]), rounding)
        assert rel(got["fp8"][1][i], ref_dx) <= rel(emu_dx[i], ref_dx) + 2 * rounding
    if impl == "dgrad_hipblaslt_topout":
        assert same(got["fp8"][2], got["bf16_bwd"][2])
    else:
        assert torch.isfinite(got["fp8"][2]).all()
        rounding = rel(got["bf16_bwd"][2], ref_dw)
        assert rel(got["fp8"][2], emu_dw) <= 2 * rounding, (rel(got["fp8"][2], emu_dw), rounding)
        assert rel(got["fp8"][2], ref_dw) <= rel(emu_dw, ref_dw) + 2 * rounding
    destroy_num_microbatches_calculator()


@pytest.mark.skipif(not _have_turbo_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
def test_tuned_gemms_follow_the_switch_and_restore_tunableop(monkeypatch):
    """PRIMUS_OUT_TUNED_GEMMS: TunableOp on with tuning off while the switch is set; unset again, TunableOp's
    settings are back as they were before."""
    import torch

    from primus.backends.megatron.core.extensions import primus_turbo as pt

    tun = torch.cuda.tunable
    before = (tun.is_enabled(), tun.tuning_is_enabled())
    monkeypatch.setenv("PRIMUS_OUT_TUNED_GEMMS", "1")
    try:
        pt._pin_tuned_gemms()
        assert tun.is_enabled() and not tun.tuning_is_enabled()
        pt._pin_tuned_gemms()  # read once
        monkeypatch.setenv("PRIMUS_OUT_TUNED_GEMMS", "0")
        pt._pin_tuned_gemms()
        assert (tun.is_enabled(), tun.tuning_is_enabled()) == before
    finally:
        pt.unpin_tuned_gemms()


@pytest.mark.skipif(not _have_turbo_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
def test_fp8_transpose_and_column_cast():
    import torch
    from primus_turbo.pytorch.core.low_precision import float8_e4m3

    from primus.backends.megatron.core.extensions._triton.output_rowwise_dgrad import (
        cast_cols_t,
        transpose_2d,
    )

    q = torch.randn(300, 520, device="cuda").to(float8_e4m3)
    assert torch.equal(transpose_2d(q).view(torch.uint8), q.view(torch.uint8).t().contiguous())
    x = torch.randn(300, 520, device="cuda").bfloat16()
    rs = torch.rand(300, device="cuda") + 0.5
    y_t, s_inv = cast_cols_t(x, q.dtype, row_scale=rs)
    assert y_t.shape == (520, 300)
    back = y_t.t().float() * s_inv.view(1, -1)
    ref = x.float() * rs.view(-1, 1)
    assert ((back - ref).norm() / ref.norm()).item() < 0.04
