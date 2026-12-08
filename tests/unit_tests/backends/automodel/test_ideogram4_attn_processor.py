###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the Ideogram-4 var-len attention processor.

WHAT THESE ARE DEFENDING:
  The processor chooses between four paths, and choosing wrong is silent in three
  of the four cases. So each test below pins WHICH path a given set of conditions
  takes, by recording which kernel was called rather than by inspecting the output:

    * a provided packing must take the var-len path and must NOT look at the mask,
      because that is the only path that is both exact on ragged batches and free
      of the device-to-host reads that graph-break under compilation;
    * a padded batch with no provided packing must derive the packing from the
      mask, not fall through to dense -- dense would let padding attend to real
      tokens and corrupt training with no error;
    * a trivial mask must take dense, because packing would be busywork;
    * an additive float mask must go back to the original dispatch rather than be
      reinterpreted as boundaries.

  The stale-packing guard is the other load-bearing test. The buffer outlives the
  step that published it, so a caller that bypasses the adapter would otherwise
  attend on a packing built for a different batch size. The guard compares only
  static shapes, so it is free, and it turns a silent corruption into an error.

The kernels are replaced with recorders everywhere except one GPU-only class,
which measures the var-len path against fp32 masked SDPA. Everything else
measures dispatch, which is where the silent mistakes live.
"""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.automodel.models.ideogram4 import varlen_utils  # noqa: E402
from primus.backends.automodel.models.ideogram4 import (  # noqa: E402
    attn_processor,
    cu_seqlens,
    packing_buffer,
)


class FakeAttention(torch.nn.Module):
    """Minimal stand-in for Ideogram4Attention: the projections and norms the
    processor calls, and nothing else."""

    def __init__(self, dim=16, num_heads=2, head_dim=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.to_q = torch.nn.Linear(dim, inner, bias=False)
        self.to_k = torch.nn.Linear(dim, inner, bias=False)
        self.to_v = torch.nn.Linear(dim, inner, bias=False)
        self.norm_q = torch.nn.Identity()
        self.norm_k = torch.nn.Identity()
        self.to_out = torch.nn.ModuleList([torch.nn.Linear(inner, dim, bias=False)])
        self.processor = attn_processor.Ideogram4VarlenAttnProcessor()


@pytest.fixture
def recorder(monkeypatch):
    """Replace both kernels with recorders returning correctly shaped zeros."""
    calls = []

    def fake_varlen(q, k, v, cu, max_seqlen, *, deterministic=False):
        calls.append(
            {
                "path": "varlen",
                "cu_seqlens": cu.tolist(),
                "max_seqlen": max_seqlen,
                "deterministic": deterministic,
                "tokens": q.shape[0],
            }
        )
        return torch.zeros_like(q)

    def fake_dense(q, k, v, *, deterministic=False):
        calls.append({"path": "dense", "deterministic": deterministic})
        return torch.zeros_like(q)

    monkeypatch.setattr(varlen_utils, "varlen_flash_attention", fake_varlen)
    monkeypatch.setattr(varlen_utils, "dense_flash_attention", fake_dense)
    return calls


def rotary_for(batch, seq_len, head_dim):
    """Identity rotary embedding, so it cannot perturb what is being measured."""
    cos = torch.ones(batch, seq_len, head_dim)
    sin = torch.zeros(batch, seq_len, head_dim)
    return cos, sin


def mask_for(text_lengths, max_text, num_image):
    ids = torch.tensor([[0] * (max_text - n) + [1] * (n + num_image) for n in text_lengths])
    return (ids[:, :, None] == ids[:, None, :]).unsqueeze(1)


def run(processor, attn, batch, seq_len, dim=16, mask=None):
    hidden = torch.randn(batch, seq_len, dim)
    return processor(attn, hidden, mask, rotary_for(batch, seq_len, attn.head_dim))


class TestPathSelection:
    def test_a_provided_packing_takes_the_varlen_path(self, recorder):
        attn = FakeAttention()
        packing = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)
        attn.register_buffer(packing_buffer.PACKING_ATTR, packing, persistent=False)
        setattr(attn, packing_buffer.BOUND_ATTR, cu_seqlens.static_max_seqlen(8, 4))

        run(attn.processor, attn, batch=2, seq_len=12)
        assert [c["path"] for c in recorder] == ["varlen"]
        assert recorder[0]["cu_seqlens"] == packing.tolist()
        assert recorder[0]["max_seqlen"] == 11

    def test_a_provided_packing_ignores_the_mask_entirely(self, recorder):
        """The model still materializes a mask; on this path it is dead weight, and
        reading it would reintroduce the host synchronization the packing exists to
        avoid."""
        attn = FakeAttention()
        packing = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)
        attn.register_buffer(packing_buffer.PACKING_ATTR, packing, persistent=False)

        # A mask that disagrees with the packing. The packing must win.
        wrong_mask = torch.ones(2, 1, 12, 12, dtype=torch.bool)
        run(attn.processor, attn, batch=2, seq_len=12, mask=wrong_mask)
        assert recorder[0]["path"] == "varlen"
        assert recorder[0]["cu_seqlens"] == packing.tolist()

    def test_an_explicit_argument_beats_the_buffer(self, recorder):
        """So a future kwargs route could override the transport without the
        processor changing."""
        attn = FakeAttention()
        buffered = cu_seqlens.build_cu_seqlens([1, 1], max_text_tokens=8, num_image_tokens=4)
        attn.register_buffer(packing_buffer.PACKING_ATTR, buffered, persistent=False)
        explicit = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)

        hidden = torch.randn(2, 12, 16)
        attn.processor(attn, hidden, None, rotary_for(2, 12, 8), cu_seqlens=explicit, max_seqlen=11)
        assert recorder[0]["cu_seqlens"] == explicit.tolist()

    def test_a_padded_batch_with_no_packing_derives_it_from_the_mask(self, recorder):
        """It must NOT fall through to dense: dense over a padded row lets padding
        attend to real tokens, which corrupts training with no error."""
        attn = FakeAttention()
        mask = mask_for([3, 5], max_text=8, num_image=4)
        run(attn.processor, attn, batch=2, seq_len=12, mask=mask)
        assert recorder[0]["path"] == "varlen"
        expected = cu_seqlens.build_cu_seqlens([3, 5], 8, 4)
        assert recorder[0]["cu_seqlens"] == expected.tolist()

    def test_a_trivial_mask_takes_dense(self, recorder):
        """One full segment per row means the mask says nothing, so packing would
        be busywork."""
        attn = FakeAttention()
        mask = torch.ones(2, 1, 12, 12, dtype=torch.bool)
        run(attn.processor, attn, batch=2, seq_len=12, mask=mask)
        assert recorder[0]["path"] == "dense"

    def test_no_mask_takes_dense(self, recorder):
        attn = FakeAttention()
        run(attn.processor, attn, batch=2, seq_len=12, mask=None)
        assert recorder[0]["path"] == "dense"

    def test_the_non_deterministic_backward_is_used(self, recorder):
        attn = FakeAttention()
        run(attn.processor, attn, batch=2, seq_len=12, mask=None)
        assert recorder[0]["deterministic"] is False


class TestAdditiveMask:
    def test_it_defers_to_the_original_dispatch(self, monkeypatch, recorder):
        """An additive mask carries magnitudes rather than boundaries, so it has no
        var-len form and must not be reinterpreted as one."""
        dispatched = []

        def fake_dispatch(q, k, v, attn_mask=None, backend=None, parallel_config=None):
            dispatched.append(attn_mask)
            return torch.zeros_like(q)

        module = pytest.importorskip("types")  # build a stand-in diffusers dispatch module
        import sys

        fake_module = module.ModuleType("diffusers.models.attention_dispatch")
        fake_module.dispatch_attention_fn = fake_dispatch
        monkeypatch.setitem(sys.modules, "diffusers.models.attention_dispatch", fake_module)

        attn = FakeAttention()
        additive = torch.zeros(2, 1, 12, 12)  # float, not bool
        run(attn.processor, attn, batch=2, seq_len=12, mask=additive)

        assert len(dispatched) == 1
        assert recorder == [], "no flash kernel should have been called"

    def test_it_warns_once(self, monkeypatch, caplog, recorder):
        import sys
        import types

        fake_module = types.ModuleType("diffusers.models.attention_dispatch")
        fake_module.dispatch_attention_fn = lambda q, k, v, **kw: torch.zeros_like(q)
        monkeypatch.setitem(sys.modules, "diffusers.models.attention_dispatch", fake_module)
        monkeypatch.setattr(attn_processor, "_warned", set())

        attn = FakeAttention()
        additive = torch.zeros(2, 1, 12, 12)
        with caplog.at_level("WARNING"):
            run(attn.processor, attn, batch=2, seq_len=12, mask=additive)
            run(attn.processor, attn, batch=2, seq_len=12, mask=additive)

        warnings = [r for r in caplog.records if "non-boolean" in r.getMessage()]
        assert len(warnings) == 1


class TestDeterministicMode:
    """Every path past the additive-mask fallback calls a flash kernel whose
    backward is non-deterministic, so a run that asked torch for determinism is
    treated as torch treats its own such ops: refused in strict mode, warned about
    once in warn-only mode, rather than left silently irreproducible."""

    @pytest.fixture(autouse=True)
    def not_yet_warned(self, monkeypatch):
        monkeypatch.setattr(attn_processor, "_deterministic_warned", False)

    @pytest.fixture
    def deterministic_mode(self):
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        yield
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)

    @pytest.fixture
    def warn_only_mode(self):
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        yield
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)

    def test_deterministic_mode_is_refused(self, deterministic_mode, recorder):
        attn = FakeAttention()
        with pytest.raises(RuntimeError, match="primus_ideogram4.varlen_attention"):
            run(attn.processor, attn, batch=2, seq_len=12, mask=None)
        assert recorder == [], "no flash kernel should have been called"

    def test_warn_only_mode_warns_once_and_runs(self, warn_only_mode, recorder, caplog):
        attn = FakeAttention()
        with caplog.at_level("WARNING"):
            run(attn.processor, attn, batch=2, seq_len=12, mask=None)
            run(attn.processor, attn, batch=2, seq_len=12, mask=None)
        assert len(recorder) == 2, "both calls should have reached the flash kernel"
        warnings = [r for r in caplog.records if "warn_only=True" in r.getMessage()]
        assert len(warnings) == 1
        assert "primus_ideogram4.varlen_attention" in warnings[0].getMessage()

    def test_strict_mode_after_a_warn_only_warning_still_raises(self, warn_only_mode, recorder):
        """The warning is given once, but the mode is checked on every call."""
        attn = FakeAttention()
        run(attn.processor, attn, batch=2, seq_len=12, mask=None)
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="primus_ideogram4.varlen_attention"):
            run(attn.processor, attn, batch=2, seq_len=12, mask=None)
        assert len(recorder) == 1

    def test_the_additive_mask_fallback_still_runs(self, deterministic_mode, monkeypatch, recorder):
        """The fallback goes through diffusers' dispatch, which follows torch's own
        rules, so it stays allowed."""
        import sys
        import types

        dispatched = []

        def fake_dispatch(q, k, v, attn_mask=None, backend=None, parallel_config=None):
            dispatched.append(attn_mask)
            return torch.zeros_like(q)

        fake_module = types.ModuleType("diffusers.models.attention_dispatch")
        fake_module.dispatch_attention_fn = fake_dispatch
        monkeypatch.setitem(sys.modules, "diffusers.models.attention_dispatch", fake_module)

        attn = FakeAttention()
        additive = torch.zeros(2, 1, 12, 12)  # float, not bool
        run(attn.processor, attn, batch=2, seq_len=12, mask=additive)

        assert len(dispatched) == 1
        assert recorder == [], "no flash kernel should have been called"


class TestStalePackingGuard:
    """The buffer outlives the step that published it, so this turns a silent
    corruption into an error. It compares only static shapes, so it is free."""

    def test_a_packing_for_a_different_batch_size_is_refused(self, recorder):
        attn = FakeAttention()
        # Published for four rows, then run with two.
        stale = cu_seqlens.build_cu_seqlens([2, 2, 2, 2], max_text_tokens=8, num_image_tokens=4)
        attn.register_buffer(packing_buffer.PACKING_ATTR, stale, persistent=False)

        with pytest.raises(ValueError, match="2B\\+1"):
            run(attn.processor, attn, batch=2, seq_len=12)

    def test_the_error_says_what_to_do(self, recorder):
        attn = FakeAttention()
        stale = cu_seqlens.build_cu_seqlens([2] * 4, max_text_tokens=8, num_image_tokens=4)
        attn.register_buffer(packing_buffer.PACKING_ATTR, stale, persistent=False)

        with pytest.raises(ValueError) as excinfo:
            run(attn.processor, attn, batch=2, seq_len=12)
        assert "clear_packing" in str(excinfo.value)

    def test_a_matching_packing_passes(self, recorder):
        attn = FakeAttention()
        good = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)
        attn.register_buffer(packing_buffer.PACKING_ATTR, good, persistent=False)
        run(attn.processor, attn, batch=2, seq_len=12)
        assert recorder[0]["path"] == "varlen"

    def test_a_packing_for_another_sequence_length_is_refused(self, recorder):
        """Same batch size, so the entry count matches; the token total recorded at
        publish time is what catches it. This is the eval-at-another-resolution case."""
        model = torch.nn.Sequential(FakeAttention())
        published = cu_seqlens.build_cu_seqlens([1, 2], max_text_tokens=5, num_image_tokens=4)
        packing_buffer.publish_packing(model, published, 8, device=torch.device("cpu"), required=True)

        with pytest.raises(ValueError, match="covers 18 tokens but this batch has 40"):
            run(model[0].processor, model[0], batch=2, seq_len=20)
        assert recorder == []

    def test_a_published_packing_of_the_right_length_passes(self, recorder):
        model = torch.nn.Sequential(FakeAttention())
        published = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)
        packing_buffer.publish_packing(model, published, 11, device=torch.device("cpu"), required=True)
        run(model[0].processor, model[0], batch=2, seq_len=12)
        assert recorder[0]["path"] == "varlen"


class _FakeGroup:
    def __init__(self, degree):
        self.degree = degree

    def size(self):
        return self.degree


@pytest.fixture
def ulysses(monkeypatch):
    """A Ulysses degree on the processor with a single-process stand-in for the
    exchange: it produces the shapes the all-to-all would, so the guards and the
    kernel call see what they would see on a real CP rank. The exchange itself is
    tested on GPUs, against the unsplit model."""
    from primus.backends.automodel.models.ideogram4 import varlen_cp

    def enable(degree):
        group = _FakeGroup(degree)
        monkeypatch.setattr(varlen_cp, "ulysses_group", lambda config: group)

        def seq_to_head(x, g, n):
            return x.repeat(1, n, 1, 1)[:, :, : x.shape[2] // n]

        def head_to_seq(y, g, n):
            return y[:, : y.shape[1] // n].repeat(1, 1, n, 1)

        monkeypatch.setattr(varlen_cp, "seq_to_head", seq_to_head)
        monkeypatch.setattr(varlen_cp, "head_to_seq", head_to_seq)

    return enable


class TestContextParallel:
    """Under Ulysses CP the module holds L/n tokens of every row and the packing
    describes the full rows. Only the packed path has a CP form."""

    def test_the_packed_path_runs_over_the_full_rows(self, recorder, ulysses):
        ulysses(2)
        model = torch.nn.Sequential(FakeAttention())
        packing = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)
        packing_buffer.publish_packing(model, packing, 11, device=torch.device("cpu"), required=True)
        out = run(model[0].processor, model[0], batch=2, seq_len=6)
        assert out.shape == (2, 6, 16)
        assert recorder[0]["path"] == "varlen"
        assert recorder[0]["tokens"] == 2 * 12
        assert recorder[0]["cu_seqlens"] == packing.tolist()

    def test_heads_are_padded_to_a_multiple_of_the_degree(self, recorder, ulysses):
        """Two heads at degree 4 run as one padded head per rank."""
        ulysses(4)
        model = torch.nn.Sequential(FakeAttention())
        packing = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)
        packing_buffer.publish_packing(model, packing, 11, device=torch.device("cpu"), required=True)
        out = run(model[0].processor, model[0], batch=2, seq_len=3)
        assert out.shape == (2, 3, 16)
        assert recorder[0]["tokens"] == 2 * 12

    def test_a_packing_for_the_local_rows_is_refused(self, recorder, ulysses):
        """A packing of L/n-token rows would attend within the shard."""
        ulysses(2)
        model = torch.nn.Sequential(FakeAttention())
        local = cu_seqlens.build_cu_seqlens([1, 2], max_text_tokens=3, num_image_tokens=3)
        packing_buffer.publish_packing(model, local, 5, device=torch.device("cpu"), required=True)
        with pytest.raises(ValueError, match="covers 12 tokens but this batch has 24"):
            run(model[0].processor, model[0], batch=2, seq_len=6)
        assert recorder == []

    @pytest.mark.parametrize("mask", [None, "segments"])
    def test_without_a_packing_it_raises(self, recorder, ulysses, mask):
        """The dense and mask-derived paths have no exchange."""
        ulysses(2)
        attn = FakeAttention()
        m = mask_for([3, 5], max_text=8, num_image=4) if mask else None
        with pytest.raises(ValueError, match="precomputed packing"):
            run(attn.processor, attn, batch=2, seq_len=6, mask=m)
        assert recorder == []


class TestUlyssesGroup:
    def test_no_config_or_degree_one_is_no_cp(self):
        import types

        from primus.backends.automodel.models.ideogram4 import varlen_cp

        assert varlen_cp.ulysses_group(None) is None
        cfg = types.SimpleNamespace(ring_degree=1, ulysses_degree=1)
        assert varlen_cp.ulysses_group(types.SimpleNamespace(context_parallel_config=cfg)) is None

    def test_the_group_comes_from_the_ulysses_mesh(self):
        import types

        from primus.backends.automodel.models.ideogram4 import varlen_cp

        group = object()
        mesh = types.SimpleNamespace(get_group=lambda: group)
        cfg = types.SimpleNamespace(ring_degree=1, ulysses_degree=2, _ulysses_mesh=mesh)
        assert varlen_cp.ulysses_group(types.SimpleNamespace(context_parallel_config=cfg)) is group

    def test_a_ring_degree_is_refused(self):
        import types

        from primus.backends.automodel.models.ideogram4 import varlen_cp

        cfg = types.SimpleNamespace(ring_degree=2, ulysses_degree=1)
        with pytest.raises(ValueError, match="Ulysses"):
            varlen_cp.ulysses_group(types.SimpleNamespace(context_parallel_config=cfg))


class TestPackingShapes:
    def test_the_packed_token_count_matches_the_batch(self, recorder):
        attn = FakeAttention()
        packing = cu_seqlens.build_cu_seqlens([3, 5], max_text_tokens=8, num_image_tokens=4)
        attn.register_buffer(packing_buffer.PACKING_ATTR, packing, persistent=False)
        run(attn.processor, attn, batch=2, seq_len=12)
        assert recorder[0]["tokens"] == 2 * 12

    def test_the_output_keeps_the_input_shape(self, recorder):
        attn = FakeAttention()
        out = run(attn.processor, attn, batch=2, seq_len=12, mask=None)
        assert out.shape == (2, 12, 16)


class TestDtypeHandling:
    def test_rotary_promotion_is_cast_back(self, monkeypatch):
        """Rotary multiplies q and k by a float32 cos and sin, promoting them.
        Torch SDPA is autocast-aware and downcasts at its boundary; the flash op is
        not, so the cast has to happen in the processor to match the path it
        replaced. Without it the kernel receives mismatched dtypes."""
        seen = {}

        def fake_dense(q, k, v, *, deterministic=False):
            seen["q"] = q.dtype
            seen["k"] = k.dtype
            seen["v"] = v.dtype
            return torch.zeros_like(q)

        monkeypatch.setattr(varlen_utils, "dense_flash_attention", fake_dense)

        attn = FakeAttention().to(torch.bfloat16)
        hidden = torch.randn(2, 12, 16, dtype=torch.bfloat16)
        # float32 rotary, as the model produces.
        cos = torch.ones(2, 12, 8, dtype=torch.float32)
        sin = torch.zeros(2, 12, 8, dtype=torch.float32)
        attn.processor(attn, hidden, None, (cos, sin))

        assert seen["q"] == seen["v"] == torch.bfloat16
        assert seen["k"] == torch.bfloat16


def _rel_err(got, ref):
    return ((got.float() - ref.float()).norm() / ref.float().norm()).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
class TestNumericsAgainstMaskedSdpa:
    """The exactness claim, measured: the processor's var-len path on a ragged,
    left-padded batch against fp32 masked SDPA over the mask the model builds."""

    TEXT_LENGTHS = [1, 37, 64, 20]
    MAX_TEXT, NUM_IMAGE, HEADS, HEAD_DIM = 65, 192, 4, 64

    @pytest.fixture
    def qkv(self):
        pytest.importorskip("primus_turbo.pytorch.ops")
        generator = torch.Generator(device="cuda").manual_seed(0)
        batch, length = len(self.TEXT_LENGTHS), self.MAX_TEXT + self.NUM_IMAGE
        shape = (batch, length, self.HEADS, self.HEAD_DIM)
        return [
            (0.5 * torch.randn(shape, device="cuda", generator=generator)).to(torch.bfloat16)
            for _ in range(3)
        ]

    def _reference(self, q, k, v):
        ids = torch.tensor(
            [[0] * (self.MAX_TEXT - n) + [1] * (n + self.NUM_IMAGE) for n in self.TEXT_LENGTHS],
            device="cuda",
        )
        mask = (ids[:, :, None] == ids[:, None, :]).unsqueeze(1)
        out = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2), attn_mask=mask
        )
        return out.transpose(1, 2)

    def _packed(self, q, k, v):
        packing = cu_seqlens.build_cu_seqlens(self.TEXT_LENGTHS, self.MAX_TEXT, self.NUM_IMAGE, device="cuda")
        bound = cu_seqlens.static_max_seqlen(self.MAX_TEXT, self.NUM_IMAGE)
        return attn_processor.Ideogram4VarlenAttnProcessor()._attention(q, k, v, None, packing, bound)

    def test_the_forward_matches(self, qkv):
        got = self._packed(*qkv)
        assert got.shape == qkv[0].shape
        assert _rel_err(got, self._reference(*qkv)) < 2e-2

    def test_the_gradients_match(self, qkv):
        mine = [t.clone().requires_grad_(True) for t in qkv]
        theirs = [t.float().clone().requires_grad_(True) for t in qkv]
        seed = torch.randn(qkv[0].shape, device="cuda")

        self._packed(*mine).float().backward(seed)
        self._reference(*theirs).backward(seed)
        for name, a, b in zip("qkv", mine, theirs):
            assert torch.isfinite(a.grad).all(), f"grad_{name} is not finite"
            assert _rel_err(a.grad, b.grad) < 5e-2, f"grad_{name} disagrees with masked SDPA"


class TestSettings:
    def test_varlen_is_off_by_default(self):
        assert attn_processor.is_varlen_attn_enabled() is False

    def test_precompute_defaults_on(self):
        assert attn_processor.precompute_cu_seqlens_enabled() is True

    def test_precompute_is_inactive_without_the_processor(self):
        """Both switches have to be on. Precomputing for a run whose processor was
        never installed costs a build and a reserved token position for nothing,
        because the stock processor has no packing parameter."""
        assert attn_processor.precompute_cu_seqlens_enabled() is True
        assert attn_processor.precompute_cu_seqlens_active() is False

    def test_both_switches_on_activates_it(self, set_option):
        set_option("primus_ideogram4.varlen_attention", True)
        assert attn_processor.precompute_cu_seqlens_active() is True

    def test_the_kill_switch_deactivates_it(self, set_option):
        set_option("primus_ideogram4.varlen_attention", True)
        set_option("primus_ideogram4.precompute_cu_seqlens", False)
        assert attn_processor.precompute_cu_seqlens_active() is False


class TestProcessorSignature:
    def test_the_packing_parameters_are_named(self):
        """diffusers filters forwarded kwargs against this signature, so naming
        them is what would let a kwargs route work at all -- a **kwargs-only
        processor would silently receive nothing."""
        import inspect

        params = inspect.signature(attn_processor.Ideogram4VarlenAttnProcessor.__call__).parameters
        assert "cu_seqlens" in params
        assert "max_seqlen" in params

    def test_the_diffusers_discovery_attributes_are_present(self):
        cls = attn_processor.Ideogram4VarlenAttnProcessor
        assert hasattr(cls, "_attention_backend")
        assert hasattr(cls, "_parallel_config")


class TestInstall:
    @pytest.fixture
    def fake_stack(self, monkeypatch, set_option):
        """A fake Ideogram4Attention and var-len kernel module, so install() runs
        without the pinned diffusers or primus_turbo."""
        import sys
        import types

        class Ideogram4Attention(torch.nn.Module):
            _default_processor_cls = object
            _available_processors = []

        tf = types.ModuleType("diffusers.models.transformers.transformer_ideogram4")
        tf.Ideogram4Attention = Ideogram4Attention
        ops = types.ModuleType("primus_turbo.pytorch.ops")
        ops.flash_attn_varlen_func = lambda *a, **k: None
        # `from a.b.c import x` finds a.b.c in sys.modules without importing a.b.
        monkeypatch.setitem(sys.modules, "diffusers.models.transformers.transformer_ideogram4", tf)
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", ops)
        set_option("primus_ideogram4.varlen_attention", True)
        return Ideogram4Attention

    def test_it_is_a_no_op_when_not_requested(self):
        assert attn_processor.install() is False

    def test_it_becomes_the_default_processor(self, fake_stack):
        assert attn_processor.install() is True
        assert fake_stack._default_processor_cls is attn_processor.Ideogram4VarlenAttnProcessor

    @pytest.mark.parametrize(
        "setting", ["primus_turbo.fp8_attention", "primus_turbo.nondeterministic_attention"]
    )
    def test_a_bypassed_attention_override_is_warned_about(self, fake_stack, set_option, caplog, setting):
        """The processor calls its own kernel, so an attention-backend override
        requested alongside it never runs."""
        set_option(setting, True)
        with caplog.at_level("WARNING"):
            attn_processor.install()
        assert any(setting in r.getMessage() and "no effect" in r.getMessage() for r in caplog.records)

    def test_no_warning_without_an_override(self, fake_stack, caplog):
        with caplog.at_level("WARNING"):
            attn_processor.install()
        assert not any("no effect" in r.getMessage() for r in caplog.records)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
