###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for when the FLUX fused-op patches install and when they decline.

WHAT THESE ARE DEFENDING:
  The block patches replace a diffusers forward only when the installed code is the one they
  re-implement and no other patch has wrapped it (``pinned_source``, which also ignores docstrings,
  annotations and formatting), and the q/k patch makes its processor diffusers' default only while that default is
  diffusers' own ``FluxAttnProcessor``. Each also needs its ops in the installed Primus-Turbo (the
  adaLN patches also gfx950, the one GPU where their ops are faster). Otherwise a patch must return
  False and leave the classes as they were, so the run keeps diffusers' code. Installing twice must
  not wrap a forward twice. The q/k processor must reach every attention module built afterwards and
  compute exactly what diffusers' processor does on the calls its op does not take. The block tests
  that run the ops need a GPU; these run anywhere, with stand-ins for Primus-Turbo, which needs a GPU
  to import.

  The rotary tables reach the blocks in FP32. The processor must hand them to the op as they are, and
  in BF16 with ``flux_qk_rope_bf16_tables``. That cast is made once for the blocks of a step and kept only
  while the tables are the same, unchanged tensors: a kept cast that outlived an in-place change would
  rotate by stale angles.
"""

import functools
import importlib.util
import sys
import types

import pytest

torch = pytest.importorskip("torch")
transformer_flux = pytest.importorskip("diffusers.models.transformers.transformer_flux")

from diffusers.models.activations import GELU  # noqa: E402
from diffusers.models.attention import FeedForward  # noqa: E402
from diffusers.models.normalization import AdaLayerNormZeroSingle  # noqa: E402

from primus.backends.automodel.models.flux import (  # noqa: E402
    adaln,
    adaln_dual,
    mlp_gelu,
    pinned_source,
    qk_norm_rope,
)
from primus.backends.automodel.models.flux.attn_processor import (  # noqa: E402
    PrimusFluxAttnProcessor,
)
from primus.backends.automodel.models.flux.turbo_ops import turbo_ops  # noqa: E402

SINGLE, DUAL = transformer_flux.FluxSingleTransformerBlock, transformer_flux.FluxTransformerBlock
ATTENTION = transformer_flux.FluxAttention

known_diffusers = pytest.mark.skipif(
    not all(
        pinned_source.digest(fn) == expected
        for fn, expected in (
            (SINGLE.forward, mlp_gelu.SINGLE_FORWARD_DIGEST),
            (FeedForward.forward, mlp_gelu.FEED_FORWARD_DIGEST),
            (GELU.forward, mlp_gelu.GELU_FORWARD_DIGEST),
            (AdaLayerNormZeroSingle.forward, adaln.ADA_NORM_FORWARD_DIGEST),
            (DUAL.forward, adaln_dual.DUAL_FORWARD_DIGEST),
        )
    ),
    reason="the block patches re-implement diffusers 0.38.0's to 0.43.0's forwards",
)


def _fake_turbo(monkeypatch, *names, gfx950=True):
    """Stand-ins for ``primus_turbo.pytorch.ops`` with the ops ``names`` and for ``is_gfx950``."""
    modules = {
        name: types.ModuleType(name)
        for name in (
            "primus_turbo",
            "primus_turbo.pytorch",
            "primus_turbo.pytorch.ops",
            "primus_turbo.pytorch.core",
            "primus_turbo.pytorch.core.utils",
        )
    }
    for name, module in modules.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(modules[parent], child, module)
        monkeypatch.setitem(sys.modules, name, module)
    ops = modules["primus_turbo.pytorch.ops"]
    for name in names:
        setattr(ops, name, lambda *args, **kwargs: None)
    modules["primus_turbo.pytorch.core.utils"].is_gfx950 = lambda: gfx950
    return ops


def _not_diffusers(self, *args, **kwargs):
    """A forward whose source is not diffusers'."""


def _wrapped(fn):
    """``fn`` as another patch might wrap it."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


class _AnotherProcessor(transformer_flux.FluxAttnProcessor):
    """A default processor another patch might have installed."""


def _unchanged(**expected):
    """Whether the FLUX classes still have these forwards and default processor and no patch marker."""
    current = {
        "feed_forward": FeedForward.forward,
        "single": SINGLE.forward,
        "dual": DUAL.forward,
        "processor": ATTENTION._default_processor_cls,
    }
    markers = (
        (FeedForward, mlp_gelu._PATCHED_ATTR),
        (SINGLE, mlp_gelu._PATCHED_ATTR),
        (ATTENTION, qk_norm_rope._PATCHED_ATTR),
        (SINGLE, adaln._PATCHED_ATTR),
        (DUAL, adaln_dual._PATCHED_ATTR),
    )
    return all(current[k] is v for k, v in expected.items()) and not any(
        getattr(cls, attr, False) for cls, attr in markers
    )


_PINNED = """
def forward(self, x):
    y, z = x.chunk(2)
    return y + z
"""


def _forward(tmp_path, source):
    """The ``forward`` a module with this source defines; ``inspect.getsource`` needs it in a file."""
    path = tmp_path / f"source_{len(list(tmp_path.iterdir()))}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.forward


class TestPinnedSource:
    @pytest.mark.parametrize(
        "source",
        [
            'def forward(self, x):\n    """A docstring."""\n    y, z = x.chunk(2)\n    return y + z\n',
            "def forward(self, x: int) -> int:\n    y, z = x.chunk(2)\n    return y + z\n",
            "def forward(self, x):\n    # A comment.\n    (y, z) = x.chunk(\n        2,\n    )\n    return (y + z)\n",
            "class Block:\n    def forward(self, x):\n        y, z = x.chunk(2)\n        return y + z\nforward = Block.forward\n",
        ],
        ids=["docstring", "annotations", "formatting", "indented"],
    )
    def test_matches_the_same_code(self, source, tmp_path):
        expected = pinned_source.digest(_forward(tmp_path, _PINNED))
        assert expected is not None
        assert pinned_source.digest(_forward(tmp_path, source)) == expected

    def test_a_changed_statement_differs(self, tmp_path):
        changed = "def forward(self, x):\n    y, z = x.chunk(2)\n    return y - z\n"
        assert pinned_source.digest(_forward(tmp_path, changed)) != pinned_source.digest(
            _forward(tmp_path, _PINNED)
        )

    def test_a_wrapped_function_matches_nothing(self, tmp_path):
        assert pinned_source.digest(_wrapped(_forward(tmp_path, _PINNED))) is None


class TestTurboOps:
    def test_returns_the_ops(self, monkeypatch):
        ops = _fake_turbo(monkeypatch, "linear_gelu")
        assert turbo_ops("Test", "linear_gelu") is ops

    def test_declines_without_an_op(self, monkeypatch):
        _fake_turbo(monkeypatch, "linear_gelu")
        assert turbo_ops("Test", "linear_gelu", "adaln_modulate") is None

    def test_declines_when_not_importable(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "primus_turbo", None)
        assert turbo_ops("Test", "linear_gelu") is None

    def test_gfx950_only_declines_elsewhere(self, monkeypatch):
        ops = _fake_turbo(monkeypatch, "adaln_modulate", gfx950=False)
        assert turbo_ops("Test", "adaln_modulate", gain_on_gfx950_only=True) is None
        assert turbo_ops("Test", "adaln_modulate") is ops


class TestDeclines:
    def test_fused_gelu_without_linear_gelu(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch)
        before = dict(feed_forward=FeedForward.forward, single=SINGLE.forward)
        assert flux_fused_patches.mlp_gelu.install() is False
        assert _unchanged(**before)

    @known_diffusers
    def test_fused_gelu_keeps_a_foreign_single_stream_forward(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "linear_gelu")
        monkeypatch.setattr(SINGLE, "forward", _not_diffusers)
        assert flux_fused_patches.mlp_gelu.install() is True
        assert SINGLE.forward is _not_diffusers
        assert flux_fused_patches.mlp_gelu.single_forward() is None
        assert getattr(FeedForward, mlp_gelu._PATCHED_ATTR, False)

    @known_diffusers
    @pytest.mark.parametrize("foreign", ["feed_forward", "gelu"])
    def test_fused_gelu_keeps_a_foreign_feed_forward(self, foreign, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "linear_gelu")
        monkeypatch.setattr(FeedForward if foreign == "feed_forward" else GELU, "forward", _not_diffusers)
        feed_forward = FeedForward.forward
        assert flux_fused_patches.mlp_gelu.install() is True
        assert FeedForward.forward is feed_forward
        assert not getattr(FeedForward, mlp_gelu._PATCHED_ATTR, False)
        assert SINGLE.forward is flux_fused_patches.mlp_gelu.single_forward()

    def test_fused_gelu_on_no_known_forward(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "linear_gelu")
        monkeypatch.setattr(FeedForward, "forward", _not_diffusers)
        monkeypatch.setattr(SINGLE, "forward", _wrapped(SINGLE.forward))
        before = dict(feed_forward=FeedForward.forward, single=SINGLE.forward)
        assert flux_fused_patches.mlp_gelu.install() is False
        assert _unchanged(**before)

    def test_qk_norm_rope_over_another_default_processor(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "dit_qk_norm_rope")
        monkeypatch.setattr(ATTENTION, "_default_processor_cls", _AnotherProcessor)
        assert flux_fused_patches.qk_norm_rope.install() is False
        assert _unchanged(processor=_AnotherProcessor)

    def test_qk_norm_rope_without_the_op(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch)
        before = ATTENTION._default_processor_cls
        assert flux_fused_patches.qk_norm_rope.install() is False
        assert _unchanged(processor=before)

    def test_adaln_without_fused_gelu(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "adaln_modulate", "linear_gelu")
        before = SINGLE.forward
        assert flux_fused_patches.adaln.install() is False
        assert _unchanged(single=before)

    @known_diffusers
    def test_adaln_over_a_wrapped_fused_gelu(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "adaln_modulate", "linear_gelu")
        assert flux_fused_patches.mlp_gelu.install() is True
        monkeypatch.setattr(SINGLE, "forward", _wrapped(SINGLE.forward))
        wrapped = SINGLE.forward
        assert flux_fused_patches.adaln.install() is False
        assert SINGLE.forward is wrapped
        assert not getattr(SINGLE, adaln._PATCHED_ATTR, False)

    @known_diffusers
    def test_adaln_on_a_foreign_ada_norm(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "adaln_modulate", "linear_gelu")
        assert flux_fused_patches.mlp_gelu.install() is True
        fused_gelu = SINGLE.forward
        monkeypatch.setattr(AdaLayerNormZeroSingle, "forward", _not_diffusers)
        assert flux_fused_patches.adaln.install() is False
        assert SINGLE.forward is fused_gelu
        assert not getattr(SINGLE, adaln._PATCHED_ATTR, False)

    @pytest.mark.parametrize(
        "make_forward",
        [lambda: _not_diffusers, lambda: _wrapped(DUAL.forward)],
        ids=["foreign", "wrapped"],
    )
    def test_adaln_dual_on_another_forward(self, make_forward, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "gated_residual_adaln")
        dual = make_forward()
        monkeypatch.setattr(DUAL, "forward", dual)
        assert flux_fused_patches.adaln_dual.install() is False
        assert _unchanged(dual=dual)

    @known_diffusers
    def test_adaln_off_gfx950(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "adaln_modulate", "linear_gelu", gfx950=False)
        assert flux_fused_patches.mlp_gelu.install() is True
        fused_gelu = SINGLE.forward
        assert flux_fused_patches.adaln.install() is False
        assert SINGLE.forward is fused_gelu
        assert not getattr(SINGLE, adaln._PATCHED_ATTR, False)

    @known_diffusers
    def test_adaln_dual_off_gfx950(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "gated_residual_adaln", gfx950=False)
        before = DUAL.forward
        assert flux_fused_patches.adaln_dual.install() is False
        assert _unchanged(dual=before)


class TestQkNormRopeProcessor:
    def test_attention_built_afterwards_takes_it(self, flux_fused_patches, monkeypatch):
        ops = _fake_turbo(monkeypatch, "dit_qk_norm_rope")
        assert flux_fused_patches.qk_norm_rope.install() is True
        assert PrimusFluxAttnProcessor.dit_qk_norm_rope is ops.dit_qk_norm_rope
        assert type(ATTENTION(query_dim=64, heads=2, dim_head=32).processor) is PrimusFluxAttnProcessor

    def test_blocks_built_by_diffusers_hold_it(self, flux_fused_patches, monkeypatch):
        """diffusers' blocks pass ``processor=FluxAttnProcessor()`` explicitly, so the default class
        alone never reached them."""
        _fake_turbo(monkeypatch, "dit_qk_norm_rope")
        assert flux_fused_patches.qk_norm_rope.install() is True
        for cls in (SINGLE, DUAL):
            block = cls(dim=64, num_attention_heads=2, attention_head_dim=32)
            assert type(block.attn.processor) is PrimusFluxAttnProcessor, cls.__name__

    def test_other_processors_are_left_alone(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "dit_qk_norm_rope")
        assert flux_fused_patches.qk_norm_rope.install() is True
        attn = ATTENTION(query_dim=64, heads=2, dim_head=32, processor=_AnotherProcessor())
        assert type(attn.processor) is _AnotherProcessor

    @pytest.mark.parametrize("dual", [False, True])
    def test_calls_off_the_op_compute_what_diffusers_does(self, dual, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "dit_qk_norm_rope")
        assert flux_fused_patches.qk_norm_rope.install() is True
        torch.manual_seed(0)
        attn = ATTENTION(
            query_dim=64, heads=2, dim_head=32, added_kv_proj_dim=64 if dual else None, bias=True
        )
        hidden_states = torch.randn(2, 8, 64)
        encoder_hidden_states = torch.randn(2, 4, 64) if dual else None
        # CPU tensors, which the op does not take.
        args = (attn, hidden_states, encoder_hidden_states)
        got = PrimusFluxAttnProcessor()(*args)
        expected = transformer_flux.FluxAttnProcessor()(*args)
        if not dual:
            got, expected = (got,), (expected,)
        assert all(torch.equal(g, e) for g, e in zip(got, expected, strict=True))


BF16_TABLES = "primus_perf.flux_qk_rope_bf16_tables"


def _recording_op(monkeypatch):
    """Stand-ins for Primus-Turbo whose ``dit_qk_norm_rope`` records the tables it gets and returns zero q, k
    and v. The processor's checks for the op, which want BF16 tensors on a GPU, are passed, so that the
    processor reaches the op on the CPU."""
    from primus.backends.automodel.models.flux import attn_processor

    tables = []

    def op(qkv, w_q, w_k, cos, sin, eps, *, txt_qkv=None, **kwargs):
        tables.append((cos, sin))
        d = w_q.shape[0]
        s_out = qkv.shape[1] + (0 if txt_qkv is None else txt_qkv.shape[1])
        return tuple(qkv.new_zeros(qkv.shape[0], s_out, qkv.shape[2] // (3 * d), d) for _ in range(3))

    _fake_turbo(monkeypatch, "dit_qk_norm_rope").dit_qk_norm_rope = op
    monkeypatch.setattr(attn_processor, "fused_eps_reason", lambda *args: (1e-6, None))
    return tables


def _attention(dual):
    torch.manual_seed(0)
    attn = ATTENTION(query_dim=64, heads=2, dim_head=32, added_kv_proj_dim=64 if dual else None, bias=True)
    attn.fuse_projections()
    return attn


def _rope(dual):
    """FP32 tables, as FluxPosEmbed builds them and the blocks get them, for 8 image and 4 text tokens."""
    rows = 12 if dual else 8
    return torch.randn(rows, 32), torch.randn(rows, 32)


def _call(attn, dual, rope):
    hidden_states = torch.randn(2, 8, 64)
    encoder_hidden_states = torch.randn(2, 4, 64) if dual else None
    return PrimusFluxAttnProcessor()(attn, hidden_states, encoder_hidden_states, image_rotary_emb=rope)


class TestQkRopeBf16Tables:
    @pytest.mark.parametrize("dual", [False, True])
    def test_off_the_op_gets_the_tables_as_they_came(self, dual, flux_fused_patches, monkeypatch):
        tables = _recording_op(monkeypatch)
        assert flux_fused_patches.qk_norm_rope.install() is True
        rope = _rope(dual)
        _call(_attention(dual), dual, rope)
        assert len(tables) == 1
        assert tables[0][0] is rope[0] and tables[0][1] is rope[1]

    @pytest.mark.parametrize("dual", [False, True])
    def test_on_the_op_gets_them_in_bf16(self, dual, flux_fused_patches, monkeypatch, set_option):
        tables = _recording_op(monkeypatch)
        set_option(BF16_TABLES, True)
        assert flux_fused_patches.qk_norm_rope.install() is True
        rope = _rope(dual)
        _call(_attention(dual), dual, rope)
        assert len(tables) == 1
        for got, given in zip(tables[0], rope):
            assert got.dtype == torch.bfloat16
            assert torch.equal(got, given.to(torch.bfloat16))

    def test_on_the_calls_of_a_step_share_one_cast(self, flux_fused_patches, monkeypatch, set_option):
        """Every block of a step gets the same tables; an in-place change to them makes a fresh cast."""
        tables = _recording_op(monkeypatch)
        set_option(BF16_TABLES, True)
        assert flux_fused_patches.qk_norm_rope.install() is True
        attn, rope = _attention(False), _rope(False)
        _call(attn, False, rope)
        _call(attn, False, rope)
        assert tables[1][0] is tables[0][0] and tables[1][1] is tables[0][1]
        rope[0].mul_(2.0)
        _call(attn, False, rope)
        assert tables[2][0] is not tables[0][0]
        assert torch.equal(tables[2][0], rope[0].to(torch.bfloat16))

    @pytest.mark.parametrize("on", [False, True])
    def test_the_install_line_names_the_key_when_on(
        self, on, flux_fused_patches, monkeypatch, set_option, caplog
    ):
        _fake_turbo(monkeypatch, "dit_qk_norm_rope")
        set_option(BF16_TABLES, on)
        with caplog.at_level("INFO", logger=qk_norm_rope.__name__):
            assert flux_fused_patches.qk_norm_rope.install() is True
        lines = [r.getMessage() for r in caplog.records if "run as Primus-Turbo's" in r.getMessage()]
        assert len(lines) == 1
        assert ("flux_qk_rope_bf16_tables" in lines[0]) is on


@pytest.fixture
def no_kept_cast(monkeypatch):
    """``bf16_tables`` with nothing kept from an earlier test."""
    monkeypatch.setattr(qk_norm_rope, "_bf16_cache", None)


@pytest.mark.usefixtures("no_kept_cast")
class TestBf16Tables:
    def test_a_repeat_call_returns_the_same_tensors(self):
        cos, sin = torch.randn(8, 32), torch.randn(8, 32)
        first = qk_norm_rope.bf16_tables(cos, sin)
        assert [t.dtype for t in first] == [torch.bfloat16] * 2
        assert torch.equal(first[0], cos.to(torch.bfloat16)) and torch.equal(first[1], sin.to(torch.bfloat16))
        second = qk_norm_rope.bf16_tables(cos, sin)
        assert second[0] is first[0] and second[1] is first[1]

    @pytest.mark.parametrize("changed", [0, 1], ids=["cos", "sin"])
    def test_an_in_place_change_gives_fresh_tensors(self, changed):
        tables = torch.randn(8, 32), torch.randn(8, 32)
        first = qk_norm_rope.bf16_tables(*tables)
        tables[changed].add_(1.0)
        second = qk_norm_rope.bf16_tables(*tables)
        assert second[0] is not first[0] and second[1] is not first[1]
        assert all(torch.equal(s, t.to(torch.bfloat16)) for s, t in zip(second, tables))

    def test_other_tables_with_the_same_values_give_fresh_tensors(self):
        cos, sin = torch.randn(8, 32), torch.randn(8, 32)
        first = qk_norm_rope.bf16_tables(cos, sin)
        second = qk_norm_rope.bf16_tables(cos.clone(), sin.clone())
        assert second[0] is not first[0] and second[1] is not first[1]

    def test_bf16_tables_are_returned_as_they_are(self):
        cos, sin = torch.randn(8, 32, dtype=torch.bfloat16), torch.randn(8, 32, dtype=torch.bfloat16)
        got = qk_norm_rope.bf16_tables(cos, sin)
        assert got[0] is cos and got[1] is sin

    @pytest.mark.parametrize("case", ["inference_mode", "requires_grad"])
    def test_tables_it_must_not_keep_are_cast_on_every_call(self, case):
        """Inference tensors have no version counter to notice an in-place change by, and a kept cast of
        tables with gradients would join a later step to an earlier step's graph."""
        with torch.inference_mode(case == "inference_mode"):
            cos, sin = torch.randn(8, 32), torch.randn(8, 32)
            if case == "requires_grad":
                cos.requires_grad_()
                sin.requires_grad_()
            first = qk_norm_rope.bf16_tables(cos, sin)
            second = qk_norm_rope.bf16_tables(cos, sin)
        assert second[0] is not first[0] and second[1] is not first[1]
        assert torch.equal(second[0], first[0]) and torch.equal(second[1], first[1])
        assert qk_norm_rope._bf16_cache is None


class TestIdempotent:
    @known_diffusers
    def test_fused_gelu(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "linear_gelu")
        diffusers_single = SINGLE.forward
        assert flux_fused_patches.mlp_gelu.install() is True
        patched = FeedForward.forward, SINGLE.forward
        assert SINGLE.forward is not diffusers_single
        assert SINGLE.forward is flux_fused_patches.mlp_gelu.single_forward()
        assert flux_fused_patches.mlp_gelu.install() is True
        assert (FeedForward.forward, SINGLE.forward) == patched

    def test_qk_norm_rope(self, flux_fused_patches, monkeypatch):
        _fake_turbo(monkeypatch, "dit_qk_norm_rope")
        assert flux_fused_patches.qk_norm_rope.install() is True
        assert flux_fused_patches.qk_norm_rope.install() is True
        assert ATTENTION._default_processor_cls is PrimusFluxAttnProcessor
        assert ATTENTION._available_processors.count(PrimusFluxAttnProcessor) == 1
        init = ATTENTION.__init__
        assert flux_fused_patches.qk_norm_rope.install() is True
        assert ATTENTION.__init__ is init
