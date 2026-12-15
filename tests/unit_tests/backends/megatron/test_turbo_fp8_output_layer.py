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


@pytest.mark.skipif(not _have_turbo_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
@pytest.mark.parametrize("micro_batches", [1, 3])
def test_output_layer_runs_gemm_fp8_and_stays_close_to_bf16(micro_batches, monkeypatch):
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
        ),
    )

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
