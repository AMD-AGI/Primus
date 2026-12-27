###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_output_layer_ce_fused_topout``: what it refuses, and (on a GPU with Primus-Turbo and TE) that
the output layer with the ``hipblaslt_topout`` backward gives the same loss, dX and dW bit for bit with
the switch on (the cross entropy's backward writing the FP8 top-out cast and its transpose) as off (TE's
cross-entropy backward, then ``cast_rows_top_out`` and the transpose), with ignored labels and a
per-token grad_output, at V 8192."""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(*parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tt():
    return _load("test_turbo_fp8_output_layer_helpers", HERE, "test_turbo_fp8_output_layer.py")


@pytest.fixture(scope="module")
def mod(tt):
    return _load("fp8_output_layer_patches_ce_topout", tt.PATCHES)


ON = dict(
    turbo_fp8_output_layer_fwd_only=True,
    turbo_fp8_output_layer_bwd_rowwise=True,
    turbo_fp8_output_layer_bwd_impl="hipblaslt_topout",
    turbo_fp8_output_layer_ce_fused_topout=True,
    cross_entropy_loss_fusion=True,
    cross_entropy_fusion_impl="te",
)


def test_the_switch_needs_hipblaslt_topout_and_te_cross_entropy(mod, tt):
    mod.validate_turbo_fp8_output_layer(tt.args(**ON))
    for change in (
        dict(turbo_fp8_output_layer_bwd_impl="turbo_ck"),
        dict(turbo_fp8_output_layer_bwd_impl="dgrad_hipblaslt_topout"),
        dict(turbo_fp8_output_layer_bwd_rowwise=False),
        dict(cross_entropy_fusion_impl="native"),
        dict(cross_entropy_loss_fusion=False),
        dict(use_turbo_cross_entropy=True),
        dict(label_smoothing=0.1),
    ):
        with pytest.raises(ValueError, match="turbo_fp8_output_layer_ce_fused_topout requires"):
            mod.validate_turbo_fp8_output_layer(tt.args(**{**ON, **change}))


def test_the_switch_is_declared_off_by_default():
    import yaml

    path = os.path.join(
        HERE, "..", "..", "..", "..", "primus", "configs", "modules", "megatron", "primus_turbo.yaml"
    )
    with open(path) as f:
        assert yaml.safe_load(f)["turbo_fp8_output_layer_ce_fused_topout"] is False


def _have_gpu():
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        import primus_turbo.pytorch  # noqa: F401
        import transformer_engine.pytorch.cross_entropy  # noqa: F401
    except Exception:
        return False
    return True


def _te_cross_entropies():
    """Megatron's TE cross entropy, and with overwrite_input where the installed TE has it (the default
    te_ce_overwrite_input wrapper)."""
    from megatron.core.extensions.transformer_engine import te_parallel_cross_entropy
    from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy

    from primus.backends.megatron.patches.te_patches import (
        cross_entropy_overwrite_patches as ow,
    )

    out = {"te": te_parallel_cross_entropy}
    if ow.supports_overwrite_input(parallel_cross_entropy):
        out["te_overwrite_input"] = ow.make_overwrite_input_cross_entropy(
            te_parallel_cross_entropy, parallel_cross_entropy
        )
    return out


@pytest.mark.skipif(not _have_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
@pytest.mark.parametrize("ce_name", ["te", "te_overwrite_input"])
@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("x_std", [1.0, 4.0])
def test_switch_on_is_bitwise_the_switch_off(ce_name, fusion, x_std, tt, monkeypatch):
    import torch
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
    )

    from primus.backends.megatron.core.extensions import ce_fused_topout as cft

    if fusion:
        pytest.importorskip("fused_weight_gradient_mlp_cuda")
    ces = _te_cross_entropies()
    if ce_name not in ces:
        pytest.skip("the installed TE has no overwrite_input")
    original = ces[ce_name]
    fused = cft.make_ce_fused_topout_cross_entropy(original)
    hidden, vocab, seq, batch, micro_batches = 2880, 8192, 512, 2, 2
    base = {k: v for k, v in ON.items() if k != "turbo_fp8_output_layer_ce_fused_topout"}

    def build(on):
        pt, TC = tt._gpu_setup(micro_batches, monkeypatch, turbo_fp8_output_layer_ce_fused_topout=on, **base)
        config = TC(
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
        assert layer.ce_fused_topout is on
        return layer

    # the hipblaslt_topout dW adds the label rows with index_add_, whose atomics leave the order of equal indices open:
    # compare under torch's deterministic algorithms so the switch-off path is reproducible
    torch.use_deterministic_algorithms(True, warn_only=True)
    request_cleanup = lambda: torch.use_deterministic_algorithms(False)  # noqa: E731
    layers = {"off": build(False), "on": build(True)}
    with torch.no_grad():
        layers["on"].weight.copy_(layers["off"].weight)
    gen = torch.Generator(device="cuda").manual_seed(0)
    xs = [
        torch.randn(seq, batch, hidden, device="cuda", generator=gen).bfloat16() * x_std
        for _ in range(micro_batches)
    ]
    ys = [torch.randint(0, vocab, (seq, batch), device="cuda", generator=gen) for _ in range(micro_batches)]
    for y in ys:
        y[:3, 0] = -100  # ignored labels
    masks = [
        (torch.rand(seq, batch, device="cuda", generator=gen) > 0.1).float() for _ in range(micro_batches)
    ]
    got = {}
    for name, layer in layers.items():
        ce = fused if name == "on" else original
        layer.weight.main_grad = torch.zeros(layer.weight.shape, device="cuda", dtype=torch.float32)
        layer.weight.grad_added_to_main_grad = False
        layer.is_first_microbatch = True
        losses, dxs = [], []
        for x, y, m in zip(xs, ys, masks):
            x = x.clone().requires_grad_()
            logits, _ = layer(x)
            loss = ce(logits, y, None, False)
            # Megatron's loss: per-token loss times the mask, summed, over the token count
            (loss * m).sum().div(m.sum()).backward()
            layer.is_first_microbatch = False
            losses.append(loss.detach())
            dxs.append(x.grad)
        w = layer.weight
        got[name] = (losses, dxs, (w.main_grad if fusion else w.grad).clone())

    def same(a, b):
        return a.shape == b.shape and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )

    assert cft.bitwise_check._results.get(("turbo_fp8_output_layer_ce_fused_topout", vocab)) is True
    for i in range(micro_batches):
        assert same(got["on"][0][i], got["off"][0][i]), f"loss differs, micro-batch {i}"
        assert same(got["on"][1][i], got["off"][1][i]), f"dX differs, micro-batch {i}"
    request_cleanup()
    assert same(got["on"][2], got["off"][2]), "dW differs"
    destroy_num_microbatches_calculator()


@pytest.mark.skipif(not _have_gpu(), reason="needs a GPU with Primus-Turbo and Transformer Engine")
def test_the_kernel_outputs_are_bitwise_the_switch_off_chain():
    """q, q^T, scale_inv, index, value of the fused backward against TE's dY then cast_rows_top_out and
    transpose_2d, with a negative grad_output on an ignored row (TE writes +0 there)."""
    import torch

    from primus.backends.megatron.core.extensions import ce_fused_topout as cft

    original = _te_cross_entropies()["te"]
    rows, vocab = 300, 8192
    gen = torch.Generator(device="cuda").manual_seed(2)
    x = (torch.randn(rows, vocab, device="cuda", generator=gen) * 3).bfloat16()
    y = torch.randint(0, vocab, (rows,), device="cuda", generator=gen)
    y[1], y[2] = -100, -100
    x[4, y[4]] = x[4].max()  # label at the row max
    up = torch.rand(rows, device="cuda", generator=gen) / rows
    up[1] = -up[1]
    up[5] = -up[5]
    leaf = x.unsqueeze(1).clone().requires_grad_()
    loss_ref = original(leaf.mul(1), y.unsqueeze(1), None, False)
    (dy,) = torch.autograd.grad(loss_ref, leaf, up.view(rows, 1))
    q, s, i, v = cft.cast_rows_top_out(dy.view(rows, vocab).contiguous(), cft._fp8_dtype(), take_top=True)
    qt = cft.transpose_2d(q)
    loss, stats = cft._loss_and_stats(x, y)
    (fq, fs, fi, fv), fqt = cft._fused_cast(x, y, stats, up)
    as_bytes = lambda t: t.contiguous().view(torch.uint8)  # noqa: E731
    assert torch.equal(loss.view(torch.int32), loss_ref.detach().reshape(-1).view(torch.int32))
    assert torch.equal(as_bytes(fq), as_bytes(q)) and torch.equal(as_bytes(fqt), as_bytes(qt))
    assert (
        torch.equal(fs, s) and torch.equal(fi, i) and torch.equal(fv.view(torch.int32), v.view(torch.int32))
    )
