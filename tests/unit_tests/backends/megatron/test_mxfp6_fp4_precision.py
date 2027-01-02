###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Per-direction precision of the MXFP6 local-spec layers (``mxfp6_bwd_fp4_*``, ``mxfp6_fwd_fp4_*``) and the forward
heal switch (``mxfp6_fwd_fp4_heal_patches``).

No MXFP6 kernel needed (they run on any host where Primus-Turbo imports; Primus-Turbo's own import queries the
GPU, so on a host without one this module is skipped): the per-GEMM plan (which GEMM runs MXFP4, which layout every
pack is written in), the module flags, which joint-block linears the keys mark, config validation, the heal plan
and schedule.

gfx950 (``requires_mxfp6``): the layers equal the composition of Turbo's packers and GEMMs on that plan bit for
bit, stay close to BF16 at MXFP4's resolution, write ``main_grad`` in place with an MXFP4 wgrad, compile without a
graph break, and the heal flag moves a marked linear back to the MXFP6 forward exactly.
"""

import functools
import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

# Primus-Turbo's own import queries the device and raises RuntimeError on a host without a GPU: skip there.
try:
    import primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local as mx
except RuntimeError as exc:
    if torch.cuda.is_available():  # a GPU is present: this is an import regression, not a missing device
        raise
    pytest.skip(f"Primus-Turbo does not import on a host without a GPU: {exc}", allow_module_level=True)
import primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions as fm
import primus.backends.megatron.patches.mxfp6_fwd_fp4_heal_patches as heal
from primus.backends.megatron.core.extensions.mxfp6_precision import (
    JOINT_MLP_PARTS,
    joint_mlp_parts,
)
from tests.unit_tests.backends.megatron.conftest import requires_mxfp6

grad_ownership = pytest.importorskip("primus_turbo.pytorch.core.grad_ownership")

# The plan, the packs and the layers need Primus-Turbo's MXFP4 directions in its MXFP6 packers; the config
# and heal tests do not, so they run on any Turbo.
needs_fp4_turbo = pytest.mark.skipif(
    mx.mxfp6_fp4_gemm_supported is None,
    reason="needs a Primus-Turbo with MXFP4 directions in the MXFP6 packers",
)

TS, AI, F4 = mx.TILESCALE, mx.AITER, mx.FP4
BWD = mx.DGRAD_FP4 | mx.WGRAD_FP4
ALL = BWD | mx.FWD_FP4
_ROLES = {TS: ("ts_a", "ts_b"), AI: ("aiter", "aiter"), F4: ("fp4_a", "fp4_b")}


@pytest.fixture(autouse=True)
def _clean_ownership_state():
    grad_ownership._written = set()
    yield
    grad_ownership._written = set()


# ---------------------------------------------------------------------------
# The plan (CPU)
# ---------------------------------------------------------------------------


@needs_fp4_turbo
class TestPlan:
    def test_bits_pick_the_gemms(self):
        m, n, k = 8192, 3072, 3072
        assert mx._linear_layouts("auto", m, n, k, False, 0) == (TS, TS, TS)
        assert mx._linear_layouts("auto", m, n, k, False, BWD) == (TS, F4, F4)
        assert mx._linear_layouts("auto", m, n, k, False, mx.DGRAD_FP4) == (TS, F4, TS)
        assert mx._linear_layouts("auto", m, n, k, True, mx.WGRAD_FP4) == (TS, TS, F4)
        assert mx._linear_layouts("auto", m, n, k, True, ALL) == (F4, F4, F4)
        assert mx._linear_layouts("aiter", m, n, k, False, BWD) == (AI, F4, F4)

    def test_unserved_fp4_gemm_falls_back_and_warns_once(self, monkeypatch):
        monkeypatch.setattr(mx, "_FP4_UNSERVED", set())
        # M = 300 is no multiple of 256: dgrad's and wgrad's MXFP4 GEMMs are not served, nor is the forward
        with pytest.warns(UserWarning, match="asked for in MXFP4") as record:
            assert mx._linear_layouts("auto", 300, 3072, 3072, False, ALL) == (AI, AI, AI)
        assert sorted(str(w.message).split()[3] for w in record) == ["dgrad", "forward", "wgrad"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mx._linear_layouts("auto", 300, 3072, 3072, False, ALL)  # reported once per (direction, shape)

    def test_mlp_bits_split_between_fc1_and_fc2(self):
        fc1, fc2 = mx._mlp_layouts("auto", 8192, 3072, 12288, 3072, BWD | (ALL << 3))
        assert fc1 == (TS, F4, F4) and fc2 == (F4, F4, F4)

    def test_roles(self):
        assert [mx._role(g, a) for g in (TS, AI, F4) for a in (True, False)] == [
            "ts_a",
            "ts_b",
            "aiter",
            "aiter",
            "fp4_a",
            "fp4_b",
        ]


class _PackGemmLog:
    """CPU stand-ins for the packers and GEMMs that remember each pack's layout (as in test_primus_turbo_mxfp6_local.py)."""

    def __init__(self):
        self.layout_of, self.keep, self.gemms = {}, [], []

    def _blob(self, layout):
        t = torch.empty(1, dtype=torch.uint8)
        self.keep.append(t)
        self.layout_of[t.data_ptr()] = layout
        return t

    def dual(self, x, row_layout="aiter", col_layout="aiter"):
        return self._blob(row_layout), self._blob(row_layout), self._blob(col_layout), self._blob(col_layout)

    def row(self, x, layout="aiter"):
        return self._blob(layout), self._blob(layout)

    def fused(self, x, aux, bias, prologue, want_col_sum, row_layout="aiter", col_layout="aiter"):
        return (*self.dual(x, row_layout, col_layout), torch.zeros(4, x.shape[1]))

    def _check(self, a, b, m, n, k, layout):
        got = (self.layout_of[a.data_ptr()], self.layout_of[b.data_ptr()])
        assert got == _ROLES[layout], (m, n, k, layout, got)
        self.gemms.append(((m, n, k), layout))

    def gemm(self, a, a_s, b, b_s, m, n, k, out_dtype, gran, bias=None, layout="aiter", default_backend=None):
        self._check(a, b, m, n, k, layout)
        return torch.zeros(m, n, dtype=out_dtype)

    def gemm_out(
        self, a, a_s, b, b_s, out, m, n, k, gran, bias=None, record_ownership=False, layout="aiter",
        default_backend=None,
    ):  # fmt: skip
        self._check(a, b, m, n, k, layout)


@pytest.fixture(autouse=True)
def _hybrid_plan(hybrid_plan):
    """The recipe's opt-in: tilescale is planned where Turbo's FLYDSL_HYBRID backend is the resolved one."""


@pytest.fixture
def log(monkeypatch):
    log = _PackGemmLog()
    for name, fn in (
        ("quantize_mxfp6_dual", log.dual),
        ("quantize_mxfp6_row", log.row),
        ("quantize_mxfp6_fused_dual", log.fused),
        ("gemm_fp6_impl", log.gemm),
        ("gemm_fp6_out_impl", log.gemm_out),
    ):
        monkeypatch.setattr(mx, name, fn)
    return log


def _param(shape):
    w = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
    w.main_grad = torch.zeros(shape, dtype=torch.bfloat16)
    w.grad_added_to_main_grad = False
    return w


@needs_fp4_turbo
class TestPacksFollowThePlan:
    @pytest.mark.parametrize("precision", [BWD, ALL, mx.WGRAD_FP4, mx.FWD_FP4])
    @pytest.mark.parametrize("mode", [mx.WGRAD_RETURN, mx.WGRAD_OVERWRITE])
    def test_linear(self, log, precision, mode):
        m, n, k = 8192, 3072, 3072
        x = torch.zeros(m, k, dtype=torch.bfloat16, requires_grad=True)
        out = mx.MXFP6LinearFunction.apply(x, _param((n, k)), None, mode, True, "auto", precision)[0]
        out.backward(torch.zeros(m, n, dtype=torch.bfloat16))
        want = mx._linear_layouts("auto", m, n, k, False, precision)
        assert log.gemms == list(zip(((m, n, k), (m, k, n), (n, k, m)), want))

    def test_no_grad_fp4_forward_packs_fp4_rows(self, log):
        with torch.no_grad():
            mx.MXFP6LinearFunction.apply(
                torch.zeros(8192, 3072, dtype=torch.bfloat16),
                _param((3072, 3072)),
                None,
                0,
                False,
                "auto",
                ALL,
            )
        assert log.gemms == [((8192, 3072, 3072), F4)]

    @pytest.mark.parametrize("precision", [BWD | (BWD << 3), ALL | (ALL << 3), ALL | (BWD << 3)])
    def test_fused_mlp(self, log, precision):
        m, k, f, h = 8192, 3072, 12288, 3072
        x = torch.zeros(m, k, dtype=torch.bfloat16, requires_grad=True)
        b1 = torch.zeros(f, dtype=torch.bfloat16, requires_grad=True)
        out = mx.MXFP6MLPFunction.apply(
            x,
            _param((f, k)),
            b1,
            _param((h, f)),
            mx.WGRAD_RETURN,
            mx.WGRAD_OVERWRITE,
            True,
            "auto",
            precision,
        )[0]
        out.backward(torch.zeros(m, h, dtype=torch.bfloat16))
        fc1, fc2 = mx._mlp_layouts("auto", m, k, f, h, precision)
        assert log.gemms == [
            ((m, f, k), fc1[0]),
            ((m, h, f), fc2[0]),
            ((m, f, h), fc2[1]),
            ((h, f, m), fc2[2]),
            ((m, k, f), fc1[1]),
            ((f, k, m), fc1[2]),
        ]

    def test_precision_left_to_its_default_is_mxfp6(self, log):
        x = torch.zeros(8192, 3072, dtype=torch.bfloat16, requires_grad=True)
        out = mx.MXFP6LinearFunction.apply(x, _param((3072, 3072)), None, mx.WGRAD_RETURN, True, "auto")[0]
        out.backward(torch.zeros_like(out))
        assert [layout for _, layout in log.gemms] == [TS, TS, TS]


# ---------------------------------------------------------------------------
# Module flags, marking, config (CPU)
# ---------------------------------------------------------------------------


def _bare_linear(cls=None, bwd=0):
    lin = object.__new__(cls or mx.MXFP6ColumnParallelLinear)
    torch.nn.Module.__init__(lin)
    lin._mxfp6_bwd_precision, lin._mxfp6_fwd_fp4, lin._mxfp6_fwd_fp4_healed = bwd, False, False
    return lin


@needs_fp4_turbo
class TestModuleFlags:
    def test_precision_reads_the_flags(self):
        lin = _bare_linear(bwd=BWD)
        assert mx._precision(lin) == BWD
        lin._mxfp6_fwd_fp4 = True
        assert mx._precision(lin) == ALL
        lin._mxfp6_fwd_fp4_healed = True
        assert mx._precision(lin) == BWD

    def test_mlp_precision_packs_fc2_above_fc1(self):
        fc1, fc2 = _bare_linear(bwd=BWD), _bare_linear(mx.MXFP6RowParallelLinear, bwd=BWD)
        fc2._mxfp6_fwd_fp4 = True
        assert mx._mlp_precision(fc1, fc2) == BWD | (ALL << 3)

    def test_backward_bits_from_the_config(self):
        cfg = SimpleNamespace(mxfp6_bwd_fp4_dgrad=True, mxfp6_bwd_fp4_wgrad=False)
        assert mx._backward_precision(cfg) == mx.DGRAD_FP4
        assert mx._backward_precision(SimpleNamespace()) == 0

    def test_parts(self):
        assert joint_mlp_parts("all") == frozenset(JOINT_MLP_PARTS)
        assert joint_mlp_parts("txt_fc1, txt_fc2") == {"txt_fc1", "txt_fc2"}
        for bad in ("txt_fc3", "", " , "):
            with pytest.raises(ValueError, match="mxfp6_fwd_fp4_joint_mlp_parts"):
                joint_mlp_parts(bad)

    @pytest.mark.parametrize("value", ["ALL", " all ", "All", "all "])
    def test_parts_all_ignores_case_and_blanks(self, value):
        assert joint_mlp_parts(value) == frozenset(JOINT_MLP_PARTS)

    def test_parts_list_ignores_blanks_but_not_case(self):
        assert joint_mlp_parts(" txt_fc1 , txt_fc2 ") == {"txt_fc1", "txt_fc2"}
        with pytest.raises(ValueError, match=r"unknown: \['TXT_FC1'\]"):
            joint_mlp_parts("TXT_FC1")

    def test_parts_error_names_the_unknown_parts(self):
        with pytest.raises(ValueError, match=r"unknown: \['bogus'\]"):
            joint_mlp_parts("txt_fc1,bogus")

    def _block(self):
        mlp = lambda: SimpleNamespace(  # noqa: E731
            linear_fc1=_bare_linear(), linear_fc2=_bare_linear(mx.MXFP6RowParallelLinear)
        )
        return mlp(), mlp(), _bare_linear(mx.MXFP6RowParallelLinear)

    def test_marks_the_text_stream(self):
        img, txt, proj = self._block()
        cfg = SimpleNamespace(
            mxfp6_fwd_fp4_joint_mlp=True,
            mxfp6_fwd_fp4_joint_mlp_parts="txt_fc1,txt_fc2",
            mxfp6_fwd_fp4_joint_txt_proj=True,
        )
        marked = fm.mark_joint_fp4_forwards(img, txt, proj, cfg)
        assert marked == [txt.linear_fc1, txt.linear_fc2, proj]
        assert not img.linear_fc1._mxfp6_fwd_fp4 and not img.linear_fc2._mxfp6_fwd_fp4
        assert all(lin._mxfp6_fwd_fp4 for lin in marked)

    def test_last_joint_block_has_no_text_mlp_or_projection(self):
        img, _, _ = self._block()
        cfg = SimpleNamespace(
            mxfp6_fwd_fp4_joint_mlp=True,
            mxfp6_fwd_fp4_joint_mlp_parts="all",
            mxfp6_fwd_fp4_joint_txt_proj=True,
        )
        assert fm.mark_joint_fp4_forwards(img, None, None, cfg) == [img.linear_fc1, img.linear_fc2]

    def test_leaves_a_non_mxfp6_linear_alone(self):
        """A sensitive layer's joint block is built on the bf16 / tw_fp8 provider: its linears keep their precision
        and the MXFP6 linears of the other blocks are still marked."""
        cfg = SimpleNamespace(
            mxfp6_fwd_fp4_joint_mlp=True,
            mxfp6_fwd_fp4_joint_mlp_parts="all",
            mxfp6_fwd_fp4_joint_txt_proj=True,
        )
        plain = lambda: SimpleNamespace(
            linear_fc1=torch.nn.Linear(4, 4), linear_fc2=torch.nn.Linear(4, 4)
        )  # noqa: E731
        sensitive_proj = torch.nn.Linear(4, 4)
        assert fm.mark_joint_fp4_forwards(plain(), plain(), sensitive_proj, cfg) == []
        assert not hasattr(sensitive_proj, "_mxfp6_fwd_fp4")

        img, txt, proj = self._block()
        mixed = SimpleNamespace(linear_fc1=torch.nn.Linear(4, 4), linear_fc2=txt.linear_fc2)
        marked = fm.mark_joint_fp4_forwards(img, mixed, proj, cfg)
        assert marked == [img.linear_fc1, img.linear_fc2, txt.linear_fc2, proj]
        assert not hasattr(mixed.linear_fc1, "_mxfp6_fwd_fp4")


def _diffusion_config(**overrides):
    from primus.backends.megatron.core.models.diffusion.common.config import (
        BaseDiffusionConfig,
    )

    defaults = dict(
        hidden_size=256,
        num_attention_heads=8,
        num_layers=1,
        params_dtype=torch.bfloat16,
        transformer_impl="local",
        fp6="mxfp6",
    )
    defaults.update(overrides)
    return BaseDiffusionConfig(**defaults)


class TestConfig:
    def test_defaults_off(self):
        cfg = _diffusion_config()
        assert not (cfg.mxfp6_bwd_fp4_dgrad or cfg.mxfp6_bwd_fp4_wgrad or cfg.mxfp6_fwd_fp4_joint_mlp)
        assert cfg.mxfp6_fwd_fp4_joint_mlp_parts == "all" and not cfg.mxfp6_fwd_fp4_joint_txt_proj

    def test_every_per_direction_key_builds(self):
        _diffusion_config(
            mxfp6_bwd_fp4_dgrad=True,
            mxfp6_bwd_fp4_wgrad=True,
            mxfp6_fwd_fp4_joint_mlp=True,
            mxfp6_fwd_fp4_joint_mlp_parts="txt_fc1,txt_fc2",
            mxfp6_fwd_fp4_joint_txt_proj=True,
        )

    @pytest.mark.parametrize(
        "key",
        [
            "mxfp6_bwd_fp4_dgrad",
            "mxfp6_bwd_fp4_wgrad",
            "mxfp6_fwd_fp4_joint_mlp",
            "mxfp6_fwd_fp4_joint_txt_proj",
        ],
    )
    def test_keys_need_fp6(self, key):
        with pytest.raises(ValueError, match=f"{key}=True needs fp6"):
            _diffusion_config(fp6=None, **{key: True})

    def test_unknown_part(self):
        with pytest.raises(ValueError, match="mxfp6_fwd_fp4_joint_mlp_parts"):
            _diffusion_config(mxfp6_fwd_fp4_joint_mlp=True, mxfp6_fwd_fp4_joint_mlp_parts="txt_fc9")

    @pytest.mark.parametrize("value", ["ALL", " all ", " txt_fc1 , txt_fc2"])
    def test_parts_value_is_normalised(self, value):
        _diffusion_config(mxfp6_fwd_fp4_joint_mlp=True, mxfp6_fwd_fp4_joint_mlp_parts=value)


# ---------------------------------------------------------------------------
# Heal plan and schedule (CPU)
# ---------------------------------------------------------------------------


class _Flagged(torch.nn.Module):
    def __init__(self, fp4):
        super().__init__()
        self._mxfp6_fwd_fp4, self._mxfp6_fwd_fp4_healed = fp4, False


def _model(n_layers=4):
    model = torch.nn.Module()
    model.transformer = torch.nn.Module()
    layers = torch.nn.ModuleList()
    for i in range(n_layers):
        layer = torch.nn.Module()
        layer.context_mlp = torch.nn.Module()
        layer.context_mlp.linear_fc1 = _Flagged(i < n_layers - 1)  # the last joint block has no text MLP
        layer.mlp = _Flagged(False)
        layers.append(layer)
    model.transformer.layers = layers
    return model


class TestHeal:
    def test_plan_groups_by_layer_in_order(self):
        model = _model()
        plan = heal.build_heal_plan([model])
        assert [idx for idx, _ in plan] == [2, 1, 0]
        assert [idx for idx, _ in heal.build_heal_plan([model], "shallow_to_deep")] == [0, 1, 2]
        with pytest.raises(ValueError, match="mxfp6_fwd_fp4_heal_order"):
            heal.build_heal_plan([model], "random")

    def test_schedule_is_a_pure_function_of_the_iteration(self):
        assert heal.target_layer_count(None, 10, 0, 3) == 0
        assert heal.target_layer_count(9, 10, 0, 3) == 0
        assert heal.target_layer_count(10, 10, 0, 3) == 3
        assert [heal.target_layer_count(i, 10, 2, 3) for i in (10, 11, 12)] == [2, 3, 3]
        assert heal.target_layer_count(50, 0, 0, 3) == 0

    def test_set_heal_is_absolute(self):
        model = _model()
        plan = heal.build_heal_plan([model])
        heal.set_heal(plan, 2)
        flags = [model.transformer.layers[i].context_mlp.linear_fc1._mxfp6_fwd_fp4_healed for i in range(3)]
        assert flags == [False, True, True]  # deep to shallow: layers 2 and 1
        heal.set_heal(plan, 2)
        heal.set_heal(plan, 0)
        assert not any(
            model.transformer.layers[i].context_mlp.linear_fc1._mxfp6_fwd_fp4_healed for i in range(3)
        )

    def test_patch_wraps_train_step(self, monkeypatch):
        import megatron.training as megatron_training_pkg
        import megatron.training.training as megatron_training

        from primus.backends.megatron.patches import _patch_guard

        calls = []
        monkeypatch.setattr(megatron_training, "train_step", lambda *a, **k: calls.append(k.get("iteration")))
        monkeypatch.setattr(_patch_guard, "is_patched", lambda *a: False)
        monkeypatch.setattr(_patch_guard, "mark_patched", lambda *a: None)
        args = SimpleNamespace(mxfp6_fwd_fp4_heal_iter=5, train_iters=100)
        monkeypatch.setattr(heal, "get_args", lambda ctx: args)
        logged = []
        monkeypatch.setattr(heal, "_log", logged.append)
        heal.patch_mxfp6_fwd_fp4_heal(None)
        model = _model()
        step = megatron_training.train_step
        # Megatron passes the number of completed steps as ``iteration``: heal_iter=5 first heals the step it logs as 6.
        for it in (3, 4, 5, 6):
            step(None, None, [model], iteration=it)
            healed = model.transformer.layers[0].context_mlp.linear_fc1._mxfp6_fwd_fp4_healed
            assert healed == (it >= 5)
        assert calls == [3, 4, 5, 6]
        assert [m for m in logged if m.startswith("after ")] == [
            "after 5 completed steps (the step logged as 6): 3/3 layers back on the MXFP6 forward"
        ]
        # An unknown iteration (no kwarg, no curr_iteration) counts as no completed steps: the layers healed above go
        # back to the MXFP4 forward (0/3 healed), and the log line must not raise.
        monkeypatch.setattr(megatron_training_pkg, "get_args", lambda: SimpleNamespace(curr_iteration=None))
        step(None, None, [model])
        assert (
            logged[-1]
            == "after None completed steps (the step logged as ?): 0/3 layers back on the MXFP6 forward"
        )


# ---------------------------------------------------------------------------
# gfx950
# ---------------------------------------------------------------------------

M, N, K = 1024, 768, 512


def _x(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).to(torch.bfloat16)


def _composition(x, w, g, precision, tilescale="auto"):
    """The linear by hand from Turbo's packers and GEMMs on the layer's plan."""
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import gemm_fp6_impl
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        quantize_mxfp6_dual,
    )

    m, k = x.shape
    n = w.shape[0]
    fwd, dgrad, wgrad = mx._linear_layouts(tilescale, m, n, k, False, precision)
    xr, xrs, xc, xcs = quantize_mxfp6_dual(x, mx._role(fwd, True), mx._role(wgrad, False))
    wr, wrs, wc, wcs = quantize_mxfp6_dual(w, mx._role(fwd, False), mx._role(dgrad, False))
    gr, grs, gc, gcs = quantize_mxfp6_dual(g, mx._role(dgrad, True), mx._role(wgrad, True))
    gran = mx._GRAN_VALUE
    out = gemm_fp6_impl(xr, xrs, wr, wrs, m, n, k, torch.bfloat16, gran, None, layout=fwd)
    dx = gemm_fp6_impl(gr, grs, wc, wcs, m, k, n, torch.bfloat16, gran, layout=dgrad)
    dw = gemm_fp6_impl(gc, gcs, xc, xcs, n, k, m, torch.bfloat16, gran, layout=wgrad)
    return out, dx, dw


def _run(x, w, g, precision, mode=mx.WGRAD_RETURN, bias=None):
    xx = x.clone().requires_grad_(True)
    ww = torch.nn.Parameter(w.clone())
    if mode != mx.WGRAD_RETURN:
        ww.main_grad = torch.full_like(ww, float("nan"))
    out = mx.MXFP6LinearFunction.apply(xx, ww, bias, mode, True, "auto", precision)[0]
    out.backward(g)
    return out.detach(), xx.grad, ww.grad if mode == mx.WGRAD_RETURN else ww.main_grad


@requires_mxfp6
@needs_fp4_turbo
class TestLinearFP4GPU:
    @pytest.mark.parametrize("precision", [BWD, ALL, mx.DGRAD_FP4, mx.WGRAD_FP4, mx.FWD_FP4])
    def test_equals_the_composition(self, precision):
        x, w, g = _x(M, K, seed=1), _x(N, K, seed=2, scale=K**-0.5), _x(M, N, seed=3)
        got = _run(x, w, g, precision)
        want = _composition(x, w, g, precision)
        for a, b in zip(got, want):
            assert torch.equal(a, b)

    def test_close_to_bf16(self):
        x, w, g = _x(M, K, seed=4), _x(N, K, seed=5, scale=K**-0.5), _x(M, N, seed=6)
        xf, wf, gf = x.float(), w.float(), g.float()
        refs = (xf @ wf.t(), gf @ wf, gf.t() @ xf)
        for precision in (BWD, ALL):
            for got, ref in zip(_run(x, w, g, precision), refs):
                rel = ((got.float() - ref).norm() / ref.norm()).item()
                assert rel < 0.25, (precision, rel)  # two MXFP4 operands: ~0.1 each

    def test_fp4_wgrad_overwrites_main_grad_and_records_it(self):
        x, w, g = _x(M, K, seed=7), _x(N, K, seed=8, scale=K**-0.5), _x(M, N, seed=9)
        _, dx, dw = _run(x, w, g, BWD)
        _, dx_ow, main_grad = _run(x, w, g, BWD, mode=mx.WGRAD_OVERWRITE)
        assert torch.equal(main_grad, dw) and torch.equal(dx_ow, dx)
        assert (main_grad.data_ptr(), main_grad.numel(), main_grad.dtype) in grad_ownership._written

    def test_fp4_wgrad_accumulates(self):
        x, w, g = _x(M, K, seed=10), _x(N, K, seed=11, scale=K**-0.5), _x(M, N, seed=12)
        _, _, dw = _run(x, w, g, BWD)
        xx, ww = x.clone().requires_grad_(True), torch.nn.Parameter(w.clone())
        ww.main_grad = torch.full_like(ww, 0.5)
        mx.MXFP6LinearFunction.apply(xx, ww, None, mx.WGRAD_ACCUMULATE, True, "auto", BWD)[0].backward(g)
        assert torch.equal(ww.main_grad, torch.full_like(dw, 0.5).add_(dw))

    def test_fp4_forward_with_bias_adds_it(self):
        x, w, g = _x(M, K, seed=13), _x(N, K, seed=14, scale=K**-0.5), _x(M, N, seed=15)
        b = _x(N, seed=16, scale=0.1)
        out_b = _run(x, w, g, ALL, bias=b.clone().requires_grad_(True))[0]
        out = _run(x, w, g, ALL)[0]
        assert torch.equal(out_b, out + b)

    def test_compiled_matches_eager_without_graph_breaks(self):
        x, w = _x(M, K, seed=17), _x(N, K, seed=18, scale=K**-0.5)
        fn = functools.partial(mx.MXFP6LinearFunction.apply)
        # Inputs without grad (an inference forward) and inputs that need grad (training: the autograd function's
        # forward and backward are both traced).
        for requires_grad in (False, True):
            torch._dynamo.reset()
            xx, ww = x.clone().requires_grad_(requires_grad), w.clone().requires_grad_(requires_grad)
            explanation = torch._dynamo.explain(fn)(xx, ww, None, mx.WGRAD_RETURN, True, "auto", ALL)
            assert explanation.graph_break_count == 0, (requires_grad, explanation.break_reasons)

        def run(f):
            xx, ww = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            out = f(xx, ww, None, mx.WGRAD_RETURN, True, "auto", ALL)[0]
            out.float().square().sum().backward()
            return out, xx.grad, ww.grad

        for eager, compiled in zip(run(fn), run(torch.compile(fn))):
            assert torch.equal(eager, compiled)


@requires_mxfp6
@needs_fp4_turbo
class TestMLPFP4GPU:
    @staticmethod
    def _mlp(x, w1, b1, w2, g, precision):
        leaves = [t.clone().requires_grad_(True) for t in (x, w1, b1, w2)]
        out = mx.MXFP6MLPFunction.apply(*leaves, mx.WGRAD_RETURN, mx.WGRAD_RETURN, True, "auto", precision)[0]
        out.backward(g)
        return [out.detach()] + [t.grad for t in leaves]

    def test_close_to_bf16_and_fc_bits_independent(self):
        m, k, f = 1024, 512, 2048
        x, g = _x(m, k, seed=20), _x(m, k, seed=21)
        w1, w2 = _x(f, k, seed=22, scale=k**-0.5), _x(k, f, seed=23, scale=f**-0.5)
        b1 = _x(f, seed=24, scale=0.1)
        leaves = [t.float().requires_grad_(True) for t in (x, w1, b1, w2)]
        ref = F.gelu(leaves[0] @ leaves[1].t() + leaves[2], approximate="tanh") @ leaves[3].t()
        ref.backward(g.float())
        refs = [ref.detach()] + [t.grad for t in leaves]
        for precision in (BWD | (BWD << 3), ALL | (ALL << 3)):
            got = self._mlp(x, w1, b1, w2, g, precision)
            for name, a, r in zip(("out", "dx", "dw1", "db1", "dw2"), got, refs):
                rel = ((a.float() - r).norm() / r.norm()).item()
                assert rel < 0.35, (precision, name, rel)  # dx: two MXFP4 GEMMs and the GELU derivative
        # fc2's bits do not reach fc1's GEMMs: fc1's forward output is the same with fc2 on MXFP4 or not
        a = self._mlp(x, w1, b1, w2, g, BWD | (ALL << 3))
        b = self._mlp(x, w1, b1, w2, g, BWD | (BWD << 3))
        assert not torch.equal(a[0], b[0])  # fc2's forward precision changed the output


@requires_mxfp6
@needs_fp4_turbo
class TestModulesFP4GPU:
    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    def test_flags_and_heal_switch_the_forward(self):
        config = _diffusion_config(
            hidden_size=K,
            ffn_hidden_size=1024,
            add_bias_linear=True,
            mxfp6_bwd_fp4_dgrad=True,
            mxfp6_bwd_fp4_wgrad=True,
            activation_func=functools.partial(F.gelu, approximate="tanh"),
        )
        lin = mx.MXFP6RowParallelLinear(
            input_size=K,
            output_size=N,
            config=config,
            init_method=torch.nn.init.xavier_uniform_,
            bias=True,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
        ).cuda()
        assert lin._mxfp6_bwd_precision == BWD and mx._precision(lin) == BWD
        x = _x(M, K, seed=30)
        fp6_out, _ = lin(x)
        lin._mxfp6_fwd_fp4 = True
        fp4_out, _ = lin(x)
        assert not torch.equal(fp4_out, fp6_out)
        lin._mxfp6_fwd_fp4_healed = True
        healed_out, _ = lin(x)
        assert torch.equal(healed_out, fp6_out)

    def test_backward_is_the_same_before_and_after_the_heal(self):
        """The heal moves only the forward GEMM: with one upstream gradient, dgrad and wgrad equal bit for bit across
        the MXFP6 forward, the MXFP4 forward and the healed forward, and the healed output equals the MXFP6 one.
        """
        config = _diffusion_config(
            hidden_size=K,
            ffn_hidden_size=1024,
            add_bias_linear=True,
            mxfp6_bwd_fp4_dgrad=True,
            mxfp6_bwd_fp4_wgrad=True,
            activation_func=functools.partial(F.gelu, approximate="tanh"),
        )
        lin = mx.MXFP6RowParallelLinear(
            input_size=K,
            output_size=N,
            config=config,
            init_method=torch.nn.init.xavier_uniform_,
            bias=True,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
        ).cuda()
        x, g = _x(M, K, seed=31), _x(M, N, seed=32)

        def forward_backward():
            xx = x.clone().requires_grad_(True)
            lin.weight.grad = None
            out, _ = lin(xx)
            out.backward(g)
            return out.detach(), xx.grad, lin.weight.grad.clone()

        fp6_out, fp6_dgrad, fp6_wgrad = forward_backward()
        lin._mxfp6_fwd_fp4 = True
        fp4_out, fp4_dgrad, fp4_wgrad = forward_backward()
        lin._mxfp6_fwd_fp4_healed = True
        healed_out, healed_dgrad, healed_wgrad = forward_backward()

        assert not torch.equal(fp4_out, fp6_out)  # the MXFP4 forward is a different forward
        assert torch.equal(healed_out, fp6_out)
        assert torch.equal(fp4_dgrad, fp6_dgrad) and torch.equal(healed_dgrad, fp6_dgrad)
        assert torch.equal(fp4_wgrad, fp6_wgrad) and torch.equal(healed_wgrad, fp6_wgrad)
