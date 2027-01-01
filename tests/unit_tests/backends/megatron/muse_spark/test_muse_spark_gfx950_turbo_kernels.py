###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""``megatron.args.muse_spark_gfx950_turbo_kernels``: on gfx950, FlyDSL expert GEMMs and Turbo attention with a
Primus-Turbo that lacks the gfx950 Muse Spark kernels (AMD-AGI/Primus-Turbo#983) fall back to Turbo's default
grouped GEMM and TE's attention, with a warning; nothing changes elsewhere. CPU only."""

from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches.args import muse_spark_arg_compat_patches as m
from primus.core.patches import PatchContext

ALL_FEATURES = {"grouped_gemm.flydsl.bf16", "attention.flydsl.mha"}


def _recipe(**kw):
    """The Turbo keys of the MI355X SFT recipe, as module_config.params carries them."""
    base = dict(
        enable_primus_turbo=True,
        use_turbo_grouped_gemm=True,
        turbo_grouped_gemm_backend="bf16:flydsl",
        use_turbo_attention=True,
        turbo_attention_backend="default",
    )
    return SimpleNamespace(**{**base, **kw})


def _run(params):
    ctx = PatchContext(
        backend="megatron",
        phase="build_args",
        extra={"module_config": SimpleNamespace(params=params), "backend_args": SimpleNamespace()},
    )
    m.patch_muse_spark_gfx950_turbo_kernels(ctx)


@pytest.fixture
def on(monkeypatch):
    warnings = []
    monkeypatch.setattr(m, "warning_rank_0", warnings.append)

    def set_arch(arch, features):
        queries = []
        monkeypatch.setattr(m.gpu_arch, "is_gfx950", lambda: arch == "gfx950")
        monkeypatch.setattr(
            m.turbo_capability, "turbo_has", lambda f, a: queries.append((f, a)) or f in features
        )
        return queries, warnings

    return set_arch


def test_an_older_turbo_on_gfx950_falls_back_with_a_warning(on):
    queries, warnings = on("gfx950", set())
    params = _recipe()
    _run(params)
    assert params.turbo_grouped_gemm_backend == "default" and params.use_turbo_attention is False
    assert sorted(queries) == [("attention.flydsl.mha", "gfx950"), ("grouped_gemm.flydsl.bf16", "gfx950")]
    assert len(warnings) == 2 and all("AMD-AGI/Primus-Turbo#983" in w for w in warnings)


@pytest.mark.parametrize("features", [{"grouped_gemm.flydsl.bf16"}, {"attention.flydsl.mha"}])
def test_each_setting_follows_its_own_feature(on, features):
    on("gfx950", features)
    params = _recipe()
    _run(params)
    assert (params.turbo_grouped_gemm_backend == "bf16:flydsl") is ("grouped_gemm.flydsl.bf16" in features)
    assert params.use_turbo_attention is ("attention.flydsl.mha" in features)


def test_a_turbo_with_the_kernels_keeps_the_recipe(on):
    _, warnings = on("gfx950", ALL_FEATURES)
    params = _recipe()
    _run(params)
    assert params.turbo_grouped_gemm_backend == "bf16:flydsl" and params.use_turbo_attention is True
    assert warnings == []


@pytest.mark.parametrize("arch", ["gfx1250", "gfx942", ""])
def test_other_architectures_are_not_asked(on, arch):
    queries, _ = on(arch, set())
    params = _recipe()
    _run(params)
    assert params.turbo_grouped_gemm_backend == "bf16:flydsl" and params.use_turbo_attention is True
    assert queries == []


@pytest.mark.parametrize(
    "kw",
    [
        dict(enable_primus_turbo=False),
        dict(use_turbo_grouped_gemm=False, use_turbo_attention=False),
        dict(turbo_grouped_gemm_backend="bf16:triton", turbo_attention_backend="aiter"),
    ],
)
def test_settings_that_do_not_ask_for_the_kernels_are_left_alone(on, kw):
    _, warnings = on("gfx950", set())
    params = _recipe(**kw)
    before = dict(vars(params))
    _run(params)
    assert vars(params) == before and warnings == []


@pytest.mark.parametrize(
    "value, expected",
    [
        ("flydsl", "default"),
        ("bf16:flydsl", "default"),
        ("BF16:FlyDSL", "default"),
        ("bf16:flydsl,fp8:ck", "fp8:ck"),
        ("other:flydsl", "default"),
        ("fp8:flydsl,bf16:triton", "fp8:flydsl,bf16:triton"),
    ],
)
def test_without_flydsl_bf16(value, expected):
    assert m._without_flydsl_bf16(value) == expected
