###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""TraceableMXLinear (``fp8_linear_impl: traceable`` with mx_blockwise): slicing arithmetic and the settings checks on
CPU; on an MXFP8 GPU, bytes against Primus-Turbo's Float8Linear MX path, sliced against unsliced (also with the MXFP4
backward), one compiled graph, and the MXFP4 backward."""
import pytest
import torch

from primus.backends.automodel.quantization import _mx_linear_traceable as mx

LIMIT = mx.LIMIT


@pytest.mark.parametrize(
    "m, width, mode, expect_sliced",
    [
        (4096, 4096, "auto", False),
        (65536, 16256, "auto", False),  # just under 2^30
        (65536, 16384, "auto", True),  # exactly 2^30: already sliced
        (65536, 32768, "auto", True),
        (65536, 16300, "auto", True),  # padded to 16384 columns: 2^30
        (4096, 4096, "quantize", False),  # one slice of 2^29 elements already covers every row
        (65536, 16256, "quantize", True),  # under the limit, but forced: two slices
        (65536, 16256, "gemm", True),
        (65536, 32768, "off", False),
        (100, 32768, "quantize", False),  # one tile: nothing to slice
    ],
)
def test_slice_rows(m, width, mode, expect_sliced):
    rows = mx.slice_rows(m, width, mode)
    assert bool(rows) == expect_sliced
    if rows:
        assert rows % mx.TILE == 0
        assert rows * mx._ceil(width, mx.TILE) <= LIMIT // 2
        assert rows < m


def test_settings_validated():
    with pytest.raises(ValueError, match="fp8_linear_mx_chunk"):
        mx.TraceableMXLinear(64, 64, fp8_format=None, gemm_backend=0, chunk="sometimes")
    with pytest.raises(ValueError, match="fp8_linear_mx_backward"):
        mx.TraceableMXLinear(64, 64, fp8_format=None, gemm_backend=0, backward="mxfp2")
    with pytest.raises(ValueError, match="divisible by 32"):
        mx.TraceableMXLinear(64, 48, fp8_format=None, gemm_backend=0)


def _mx_gpu():
    if not torch.cuda.is_available():
        return False, "no GPU"
    try:
        from primus_turbo.pytorch.core.low_precision import check_mxfp8_support

        ok, why = check_mxfp8_support()
        return ok, why
    except ImportError as e:
        return False, str(e)


_OK, _WHY = _mx_gpu()
gpu = pytest.mark.skipif(not _OK, reason=f"needs an MXFP8 GPU and Primus-Turbo: {_WHY}")


def _pair(k, n, chunk="off"):
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import (
        MXFP8_BLOCK_SIZE,
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )
    from primus_turbo.pytorch.modules import Float8Linear

    cfg = Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=MXFP8_BLOCK_SIZE,
        scale_dtype=ScaleDtype.E8M0,
    )
    kw = dict(device="cuda", dtype=torch.bfloat16)
    ref = Float8Linear(k, n, bias=True, config=cfg, **kw)
    ours = mx.TraceableMXLinear(
        k, n, bias=True, fp8_format=Format.E4M3, gemm_backend=BackendType.FLYDSL.value, chunk=chunk, **kw
    )
    with torch.no_grad():
        ours.weight.copy_(ref.weight)
        ours.bias.copy_(ref.bias)
    return ref, ours


def _run(lin, x, g):
    x = x.clone().requires_grad_(True)
    y = lin(x)
    y.backward(g)
    return y.detach(), x.grad, lin.weight.grad, lin.bias.grad


@gpu
@pytest.mark.parametrize("m, k, n", [(512, 1024, 3072), (1024, 2048, 1024)])
def test_matches_float8linear_mx(m, k, n):
    torch.manual_seed(0)
    ref, ours = _pair(k, n)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    a, b = _run(ref, x, g), _run(ours, x, g)
    for name, u, v in zip(("out", "grad x", "grad w", "grad bias"), a, b):
        assert torch.equal(u, v), f"{name} differs: {(u.float() - v.float()).abs().max()}"


@gpu
def test_quantize_slices_identical():
    torch.manual_seed(1)
    m, k, n = (
        1280,
        1024,
        512,
    )  # 10 tiles of rows; quantize mode slices 2^29 / 1024 rows -> forced small slices below
    _, whole = _pair(k, n, chunk="off")
    _, sliced = _pair(k, n, chunk="quantize")
    sliced.load_state_dict(whole.state_dict())
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    rows = 256
    orig = mx.slice_rows
    mx.slice_rows = lambda mm, w, mode: 0 if mode == "off" else rows
    try:
        a, b = _run(whole, x, g), _run(sliced, x, g)
    finally:
        mx.slice_rows = orig
    for name, u, v in zip(("out", "grad x", "grad w", "grad bias"), a, b):
        assert torch.equal(u, v), f"{name} differs with sliced quantize"


@gpu
def test_gemm_slices_close():
    torch.manual_seed(2)
    m, k, n = 1280, 1024, 512
    _, whole = _pair(k, n, chunk="off")
    _, sliced = _pair(k, n, chunk="gemm")
    sliced.load_state_dict(whole.state_dict())
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    orig = mx.slice_rows
    mx.slice_rows = lambda mm, w, mode: 0 if mode == "off" else 256
    try:
        a, b = _run(whole, x, g), _run(sliced, x, g)
    finally:
        mx.slice_rows = orig
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])  # independent output rows: same bytes
    rel = ((a[2].float() - b[2].float()).norm() / a[2].float().norm()).item()
    assert rel < 1e-2, rel  # the weight gradient is summed over slices in fp32: rounding only


@gpu
def test_compiles_as_one_graph():
    from torch._dynamo.utils import counters

    torch.manual_seed(3)
    _, ours = _pair(512, 512)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def f(x):
        return torch.nn.functional.gelu(ours(x)).sum()

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(f, fullgraph=True)
    compiled(x).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    eager = x.grad.clone()
    x.grad = None
    f(x).backward()
    assert torch.allclose(eager.float(), x.grad.float(), rtol=0.05, atol=0.05)


@gpu
def test_mxfp4_backward():
    """MXFP8 forward (the same bytes as the MXFP8 path), MXFP4 gradients within FP4's error of bf16."""
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    ok, why = check_mxfp4_support()
    if not ok:
        pytest.skip(why)
    torch.manual_seed(4)
    m, k, n = 1024, 2048, 1024
    _, fp8 = _pair(k, n)
    fp4 = mx.TraceableMXLinear(
        k,
        n,
        bias=True,
        fp8_format=fp8.fp8_format,
        gemm_backend=fp8._backend,
        backward="mxfp4",
        device="cuda",
        dtype=torch.bfloat16,
    )
    fp4.load_state_dict(fp8.state_dict())
    ref = torch.nn.Linear(k, n, device="cuda", dtype=torch.bfloat16)
    ref.load_state_dict(fp8.state_dict())
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    a, b, r = _run(fp8, x, g), _run(fp4, x, g), _run(ref, x, g)
    assert torch.equal(a[0], b[0])
    for name, u, v in zip(("grad x", "grad w"), b[1:3], r[1:3]):
        assert torch.isfinite(u).all(), name
        rel = ((u.float() - v.float()).norm() / v.float().norm()).item()
        assert rel < 0.25, f"{name}: relative error {rel:.3f} against bf16"


@gpu
def test_mxfp4_forward_quantize_is_sliced():
    """With the MXFP4 backward, the forward's MXFP8 quantize follows fp8_linear_mx_chunk too: sliced output bytes equal
    unsliced ones."""
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    ok, why = check_mxfp4_support()
    if not ok:
        pytest.skip(why)
    torch.manual_seed(5)
    m, k, n = 1280, 1024, 512
    _, ref = _pair(k, n)
    lins = []
    for chunk in ("off", "quantize"):
        lin = mx.TraceableMXLinear(
            k,
            n,
            bias=True,
            fp8_format=ref.fp8_format,
            gemm_backend=ref._backend,
            chunk=chunk,
            backward="mxfp4",
            device="cuda",
            dtype=torch.bfloat16,
        )
        lin.load_state_dict(ref.state_dict())
        lins.append(lin)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    calls = []
    orig = mx.slice_rows

    def rows(mm, w, mode):
        calls.append(mode)
        return 0 if mode == "off" else 256

    mx.slice_rows = rows
    try:
        with torch.no_grad():
            whole, sliced = lins[0](x), lins[1](x)
    finally:
        mx.slice_rows = orig
    assert calls == ["off", "quantize"]
    assert torch.equal(whole, sliced)


def test_the_mx_swap_rejects_an_unknown_chunk_mode_before_swapping(monkeypatch, set_option):
    from primus.backends.automodel.quantization import fp8_linear

    _stub_turbo_modules(monkeypatch)
    set_option("primus_turbo.fp8_linear_mx_chunk", "sometimes")
    with pytest.raises(ValueError, match="fp8_linear_mx_chunk"):
        fp8_linear._replace_linears_mx(torch.nn.Module(), "transformer", cfg=None)


def test_the_mx_module_is_private_to_backend_discovery():
    """Backend discovery imports every public module of the package; this one imports torch and registers ops."""
    import pkgutil

    from primus.backends.automodel import quantization

    names = {info.name for info in pkgutil.iter_modules(quantization.__path__)}
    assert mx.__name__.rsplit(".", 1)[1] in names
    assert mx.__name__.rsplit(".", 1)[1].startswith("_")


def _stub_upstream_predicate(monkeypatch):
    import sys
    import types

    module = types.ModuleType("nemo_automodel._diffusers.auto_diffusion_pipeline")
    module._is_fp8_training_safe_linear = lambda name, linear: True
    for name in ("nemo_automodel", "nemo_automodel._diffusers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_the_mx_swap_skips_linears_that_are_not_32_wide(monkeypatch, set_option):
    from primus.backends.automodel.quantization import fp8_linear

    _stub_upstream_predicate(monkeypatch)
    shape = type("LinearShape", (), {})
    wide, narrow = shape(), shape()
    wide.in_features, wide.out_features = 4096, 1024
    narrow.in_features, narrow.out_features = 4096, 48
    assert fp8_linear.should_convert("proj", narrow) is True  # tensorwise: no block constraint
    set_option("primus_turbo.fp8_linear_impl", "traceable")
    set_option("primus_turbo.fp8_linear_granularity", "mx_blockwise")
    assert fp8_linear.should_convert("proj", wide) is True
    assert fp8_linear.should_convert("proj", narrow) is False


def _stub_turbo_modules(monkeypatch):
    import sys
    import types

    turbo_modules = types.ModuleType("primus_turbo.pytorch.modules")
    turbo_modules.Float8Linear = type("Float8Linear", (torch.nn.Linear,), {})
    for name in ("primus_turbo", "primus_turbo.pytorch"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.modules", turbo_modules)


# One non-default value for every setting of the tensorwise traceable linear.
_TENSORWISE_ONLY = [
    ("fp8_linear_delayed_scaling", True),
    ("fp8_linear_amax_warmup_steps", 4),
    ("fp8_linear_amax_refresh_interval", 8),
    ("fp8_linear_inductor_cast", True),
    ("fp8_linear_shared_input_scales", True),
    ("fp8_linear_gemm_backend", "ck"),
    ("fp8_linear_scale_log", "/tmp/scales"),
    ("fp8_linear_dgrad_layout", "nt"),
    ("fp8_linear_delayed_gradient_scale", True),
]


def test_the_tensorwise_only_list_covers_every_setting():
    from primus.backends.automodel.quantization import fp8_linear

    expected = {**fp8_linear.DELAYED_SCALING_SETTINGS, **fp8_linear.TRACEABLE_ONLY_SETTINGS}
    assert {key for key, _ in _TENSORWISE_ONLY} == set(expected)


@pytest.mark.parametrize("key, value", _TENSORWISE_ONLY)
def test_the_mx_swap_rejects_every_tensorwise_only_setting(monkeypatch, set_option, key, value):
    from primus.backends.automodel.quantization import fp8_linear

    _stub_turbo_modules(monkeypatch)
    set_option(f"primus_turbo.{key}", value)
    with pytest.raises(ValueError, match=f"primus_turbo.{key}"):
        fp8_linear._replace_linears_mx(torch.nn.Linear(64, 64), "transformer", cfg=None)


@pytest.mark.parametrize(
    "key, value",
    [
        ("fp8_linear_mx_backward", "mxfp4"),
        ("fp8_linear_mx_chunk", "off"),
        ("fp8_linear_mx_backend", "hipblaslt"),
    ],
)
def test_the_other_swaps_reject_the_mx_settings(monkeypatch, set_option, key, value):
    from types import SimpleNamespace

    from primus.backends.automodel.quantization import fp8_linear

    _stub_turbo_modules(monkeypatch)
    tensorwise = SimpleNamespace(granularity=SimpleNamespace(name="TENSORWISE"))
    monkeypatch.setattr(fp8_linear, "resolve_config", lambda: tensorwise)
    set_option(f"primus_turbo.{key}", value)
    for impl in ("turbo", "traceable"):
        set_option("primus_turbo.fp8_linear_impl", impl)
        with pytest.raises(ValueError, match=f"primus_turbo.{key}: only for fp8_linear_impl: traceable"):
            fp8_linear.replace_linears(torch.nn.Linear(64, 64), "transformer")


def test_unused_mx_settings_are_reported(set_option, caplog):
    from primus.backends.automodel.quantization import fp8_linear

    set_option("primus_turbo.fp8_linear_mx_backward", "mxfp4")
    with caplog.at_level("WARNING"):
        fp8_linear.warn_if_traceable_settings_unused()
    assert "fp8_linear_mx_backward" in " ".join(r.getMessage() for r in caplog.records)


@gpu
def test_the_large_input_slicing_is_still_needed():
    """Canary for ``fp8_linear_mx_chunk``: the row slicing exists only because Primus-Turbo's MXFP8 dual-cast quantize
    gives wrong results once its input has 2^30 elements or more (fixed by AMD-AGI/Primus-Turbo#763). While the pinned
    Primus-Turbo has the fault, one call on such a tensor differs from the sliced quantize and this test passes. When it
    starts failing, the pinned Primus-Turbo quantizes such tensors correctly: remove ``fp8_linear_mx_chunk`` and the
    slicing (``slice_rows``, the ``rows`` arguments of the quantize and GEMM ops), and this test with them."""
    m, k = 133120, 8192  # 1040 tiles of 128 rows: a little over 2^30 elements, so elements past 2^30 are read
    assert m * k > LIMIT
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 2**30:
        pytest.skip("needs about 12 GiB of free GPU memory")
    torch.manual_seed(5)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    whole = mx._quantize_dual_once(x, torch.float8_e4m3fn, False)
    sliced = mx._quantize_dual(x, torch.float8_e4m3fn, False, m // 2)  # two slices of 2^29.x elements each
    same = all(torch.equal(u, v) for u, v in zip(whole, sliced))
    del x, whole, sliced
    torch.cuda.empty_cache()
    if same:
        pytest.fail(
            "Primus-Turbo's MXFP8 dual-cast quantize is now correct at 2^30 elements or more "
            "(AMD-AGI/Primus-Turbo#763 is in the pinned Primus-Turbo): remove fp8_linear_mx_chunk and the row slicing "
            "of the traceable MX linear, and this test"
        )
