###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the shared activation-checkpointing helper.

WHY THIS TEST EXISTS:
  Both known bugs in this area come from Python truthiness, and neither is
  visible at runtime. ``"selective"`` is a non-empty string, so a bare
  ``if activation_checkpointing:`` runs the full-AC branch and the two settings
  become the same thing. ``"false"`` is also a non-empty string, so the same test
  turns checkpointing *on* for a run configured to have none. Nothing raises and
  the config echo looks right either way, so the only symptom is memory and step
  time -- which is to say, nobody notices unless they are already measuring.

  These tests pin the truth table directly. That is cheap here and expensive
  anywhere else, because the alternative is inferring the mode from a memory
  measurement on a multi-GPU run.

No torch and no AutoModel: AutoModel's AC helpers are replaced by a recording
stub that, like the real full-layer helper, swaps each chosen block in place.
"""

import importlib.util
import types

import pytest

from primus.backends.automodel.distributed import activation_checkpointing as ac


@pytest.fixture
def parallelizer():
    """Records which AC path was taken; full AC replaces blocks in place."""
    calls = {"selective": [], "wrapped": []}

    def apply_selective(model, layers, has_kv_sharing, **kwargs):
        calls["selective"].append((list(layers), has_kv_sharing, kwargs))

    def apply_full(model, layers):
        for layer in layers:
            calls["wrapped"].append(layer)
            for block_list in vars(model).values():
                hit = next((i for i, b in enumerate(block_list) if b is layer), None)
                if hit is not None:
                    block_list[hit] = ("wrapped", layer)
                    break

    return types.SimpleNamespace(
        is_selective_activation_checkpointing=lambda v: v == "selective",
        apply_selective_checkpointing_to_layers=apply_selective,
        apply_full_layer_checkpointing_to_layers=apply_full,
        calls=calls,
    )


def model_with(**attrs):
    return types.SimpleNamespace(**attrs)


class TestNormalize:
    @pytest.mark.parametrize("raw", ["false", "False", "FALSE", "0", "off", "no", "none", "", "  ", " off "])
    def test_false_like_strings_become_false(self, raw):
        assert ac.normalize(raw) is False

    @pytest.mark.parametrize("raw", ["selective", "Selective", " selective ", "SELECTIVE"])
    def test_selective_survives_as_a_string(self, raw):
        """It must not be coerced to a bool, or the caller can no longer tell it
        apart from full AC."""
        assert ac.normalize(raw) == "selective"

    @pytest.mark.parametrize("raw", ["full", "FULL", " true ", "1", "on", "yes"])
    def test_full_spellings_become_true(self, raw):
        assert ac.normalize(raw) is True

    @pytest.mark.parametrize("raw", ["selectve", "ful", "partial"])
    def test_an_unknown_string_is_refused(self, raw):
        """Truthy, so before this it ran full AC with nothing in the log."""
        with pytest.raises(ValueError, match="not recognised"):
            ac.normalize(raw)

    @pytest.mark.parametrize("raw", [True, False])
    def test_bools_pass_through(self, raw):
        assert ac.normalize(raw) is raw


class TestApply:
    def test_selective_uses_the_shared_machinery(self, parallelizer):
        model = model_with(blocks=[1, 2, 3])
        mode, count = ac.apply(parallelizer, model, ("blocks",), "selective", log_prefix="[t]")
        assert (mode, count) == (ac.MODE_SELECTIVE, 3)
        assert len(parallelizer.calls["selective"]) == 1
        assert not parallelizer.calls["wrapped"], "selective must not also wrap blocks"

    def test_full_wraps_every_block_in_place(self, parallelizer):
        blocks = [1, 2, 3]
        model = model_with(blocks=blocks)
        mode, count = ac.apply(parallelizer, model, ("blocks",), "full", log_prefix="[t]")
        assert (mode, count) == (ac.MODE_FULL, 3)
        # In place: these are ModuleLists, so the wrapper has to take the block's
        # place or nothing is checkpointed.
        assert blocks == [("wrapped", 1), ("wrapped", 2), ("wrapped", 3)]

    def test_true_means_full(self, parallelizer):
        mode, count = ac.apply(parallelizer, model_with(blocks=[1]), ("blocks",), True, log_prefix="[t]")
        assert (mode, count) == (ac.MODE_FULL, 1)

    @pytest.mark.parametrize("raw", ["false", "off", "no", "none", "", False])
    def test_false_like_does_nothing(self, parallelizer, raw):
        blocks = [1, 2, 3]
        mode, count = ac.apply(parallelizer, model_with(blocks=blocks), ("blocks",), raw, log_prefix="[t]")
        assert (mode, count) == (ac.MODE_OFF, 0)
        assert blocks == [1, 2, 3]
        assert not parallelizer.calls["selective"] and not parallelizer.calls["wrapped"]

    def test_several_block_lists_are_all_wrapped(self, parallelizer):
        """A model may split its blocks across lists -- dual-stream and
        single-stream, say -- and all of them must be covered."""
        dual, single = [1, 2], [3, 4, 5]
        model = model_with(transformer_blocks=dual, single_transformer_blocks=single)
        mode, count = ac.apply(
            parallelizer,
            model,
            ("transformer_blocks", "single_transformer_blocks"),
            "full",
            log_prefix="[t]",
        )
        assert (mode, count) == (ac.MODE_FULL, 5)
        assert dual == [("wrapped", 1), ("wrapped", 2)]
        assert single == [("wrapped", 3), ("wrapped", 4), ("wrapped", 5)]

    def test_selective_flattens_across_lists_in_one_call(self, parallelizer):
        """One call covering both lists, in a stable order."""
        model = model_with(transformer_blocks=[1, 2], single_transformer_blocks=[3])
        ac.apply(
            parallelizer,
            model,
            ("transformer_blocks", "single_transformer_blocks"),
            "selective",
            log_prefix="[t]",
        )
        assert len(parallelizer.calls["selective"]) == 1
        layers, has_kv_sharing, _kwargs = parallelizer.calls["selective"][0]
        assert layers == [1, 2, 3], "order must be stable so the logged count means something"
        assert has_kv_sharing is False, "diffusion transformers have no KV cache"

    def test_missing_block_attrs_warns_rather_than_raising(self, parallelizer):
        mode, count = ac.apply(
            parallelizer, model_with(something_else=[1]), ("blocks",), "full", log_prefix="[t]"
        )
        assert (mode, count) == (ac.MODE_NO_BLOCKS, 0)

    def test_absent_attrs_are_skipped_not_fatal(self, parallelizer):
        """A model with only one of the two lists is normal, not an error."""
        model = model_with(transformer_blocks=[1, 2])
        mode, count = ac.apply(
            parallelizer,
            model,
            ("transformer_blocks", "single_transformer_blocks"),
            "full",
            log_prefix="[t]",
        )
        assert (mode, count) == (ac.MODE_FULL, 2)

    def test_dotted_names_reach_nested_lists_and_missing_ones_are_skipped(self, parallelizer):
        """FLUX.3 holds two of its lists in a container; a missing part anywhere is skipped."""
        model = model_with(top=[1], modes=model_with(image=[2, 3]))
        mode, count = ac.apply(
            parallelizer,
            model,
            ("top", "modes.image", "modes.image_cond", "absent.image"),
            "selective",
            log_prefix="[t]",
        )
        assert (mode, count) == (ac.MODE_SELECTIVE, 3)
        assert parallelizer.calls["selective"][0][0] == [1, 2, 3]

    def test_selective_without_a_save_set_adds_nothing(self, parallelizer):
        """The stub has no save set; neither would an AutoModel that renamed it."""
        assert ac.save_attention_under_selective_ac(parallelizer) == []
        mode, _count = ac.apply(
            parallelizer, model_with(blocks=[1]), ("blocks",), "selective", log_prefix="[t]"
        )
        assert mode == ac.MODE_SELECTIVE

    def test_selective_adds_the_turbo_ops_to_the_save_set(self, parallelizer, monkeypatch):
        """apply() itself extends the set, not only a caller that asks for it."""
        parallelizer._SELECTIVE_AC_MUST_SAVE_OPS = frozenset({"mm"})
        monkeypatch.setattr(ac, "_resolve_op", lambda name: f"op:{name}")
        ac.apply(parallelizer, model_with(blocks=[1]), ("blocks",), "selective", log_prefix="[t]")
        expected = {"mm", *(f"op:{name}" for name in ac.TURBO_ATTENTION_FORWARD_OPS)}
        assert parallelizer._SELECTIVE_AC_MUST_SAVE_OPS == frozenset(expected)

    def test_full_leaves_the_save_set_alone(self, parallelizer, monkeypatch):
        parallelizer._SELECTIVE_AC_MUST_SAVE_OPS = frozenset({"mm"})
        monkeypatch.setattr(ac, "_resolve_op", lambda name: f"op:{name}")
        ac.apply(parallelizer, model_with(blocks=[1]), ("blocks",), "full", log_prefix="[t]")
        assert parallelizer._SELECTIVE_AC_MUST_SAVE_OPS == frozenset({"mm"})

    def test_enable_compile_is_forwarded(self, parallelizer):
        ac.apply(
            parallelizer,
            model_with(blocks=[1]),
            ("blocks",),
            "selective",
            enable_compile=True,
            log_prefix="[t]",
        )
        _layers, _kv, kwargs = parallelizer.calls["selective"][0]
        assert kwargs["enable_compile"] is True


class TestStride:
    """The fourth setting between selective and full: which blocks get wrapped.

    The reason it exists is that a configuration can be slightly short of memory
    and find that both full and selective AC hand back several times what was
    needed, charging recompute for all of it. Wrapping k of N blocks sheds roughly
    k/N of the peak and costs roughly k/N of the recompute, so the tests below pin
    exactly which indices are chosen -- that count is the whole interface.
    """

    @staticmethod
    def wrapped_indices(blocks):
        return [i for i, b in enumerate(blocks) if isinstance(b, tuple)]

    @pytest.mark.parametrize(
        "stride,expected",
        [
            (2, [0, 2, 4, 6, 8]),
            (3, [0, 3, 6, 9]),
            (4, [0, 4, 8]),
            (10, [0]),
            (20, [0]),  # a stride past the end still wraps the first block
        ],
    )
    def test_it_wraps_every_nth_block(self, parallelizer, stride, expected):
        blocks = list(range(10))
        model = model_with(blocks=blocks)
        mode, count = ac.apply(parallelizer, model, ("blocks",), True, stride=stride, log_prefix="[t]")
        assert mode == ac.MODE_FULL
        assert self.wrapped_indices(blocks) == expected
        assert count == len(expected)

    @pytest.mark.parametrize("stride", [0, 1])
    def test_a_stride_of_zero_or_one_is_plain_full_ac(self, parallelizer, stride):
        blocks = list(range(6))
        _mode, count = ac.apply(
            parallelizer,
            model_with(blocks=blocks),
            ("blocks",),
            True,
            stride=stride,
            log_prefix="[t]",
        )
        assert count == 6
        assert self.wrapped_indices(blocks) == list(range(6))

    def test_the_default_is_plain_full_ac(self, parallelizer):
        """So a caller that does not know about the stride is unaffected."""
        blocks = list(range(5))
        _mode, count = ac.apply(parallelizer, model_with(blocks=blocks), ("blocks",), True, log_prefix="[t]")
        assert count == 5

    def test_the_position_runs_across_block_lists(self, parallelizer):
        """A model can keep its blocks in more than one list. A stride that
        restarted per list would wrap the first block of each, giving an uneven
        spread and a total that depended on how the lists happened to be split."""
        first = [object() for _ in range(3)]
        second = [object() for _ in range(3)]
        model = model_with(dual=first, single=second)
        _mode, count = ac.apply(parallelizer, model, ("dual", "single"), True, stride=2, log_prefix="[t]")
        # Positions 0..5 across both lists, so 0, 2, 4 -> first[0], first[2], second[1].
        assert self.wrapped_indices(first) == [0, 2]
        assert self.wrapped_indices(second) == [1]
        assert count == 3

    def test_it_does_nothing_when_ac_is_off(self, parallelizer):
        blocks = list(range(4))
        mode, count = ac.apply(
            parallelizer,
            model_with(blocks=blocks),
            ("blocks",),
            False,
            stride=2,
            log_prefix="[t]",
        )
        assert (mode, count) == (ac.MODE_OFF, 0)
        assert self.wrapped_indices(blocks) == []

    def test_combining_it_with_selective_is_refused(self, parallelizer):
        """Refused rather than ignored: a caller that asked for both wanted less
        recompute than selective AC gives, and quietly handing them plain selective
        AC would look like it worked."""
        with pytest.raises(ValueError, match="different granularities"):
            ac.apply(
                parallelizer,
                model_with(blocks=[1, 2, 3]),
                ("blocks",),
                "selective",
                stride=2,
                log_prefix="[t]",
            )

    def test_a_stride_of_one_with_selective_is_fine(self, parallelizer):
        """Since it means the same thing as not asking for a stride at all."""
        mode, _count = ac.apply(
            parallelizer,
            model_with(blocks=[1, 2, 3]),
            ("blocks",),
            "selective",
            stride=1,
            log_prefix="[t]",
        )
        assert mode == ac.MODE_SELECTIVE

    @pytest.mark.parametrize("stride", [-2, 1.5, "2", True])
    def test_a_bad_stride_is_refused(self, parallelizer, stride):
        with pytest.raises(ValueError, match="positive integer"):
            ac.apply(
                parallelizer,
                model_with(blocks=[1, 2]),
                ("blocks",),
                True,
                stride=stride,
                log_prefix="[t]",
            )

    @pytest.mark.parametrize("value, attrs", [(False, ("blocks",)), (True, ("absent",))])
    def test_a_bad_stride_is_refused_even_when_nothing_would_be_wrapped(self, parallelizer, value, attrs):
        with pytest.raises(ValueError, match="positive integer"):
            ac.apply(parallelizer, model_with(blocks=[1, 2]), attrs, value, stride=-3, log_prefix="[t]")

    def test_the_count_is_reported_so_a_run_can_be_read_back(self, parallelizer, caplog):
        """The wrapped count is what converts a memory target into a setting, so it
        has to be in the log of the run that used it."""
        with caplog.at_level("INFO"):
            ac.apply(
                parallelizer,
                model_with(blocks=list(range(9))),
                ("blocks",),
                True,
                stride=3,
                log_prefix="[t]",
            )
        message = " ".join(r.getMessage() for r in caplog.records)
        assert "3 of 9" in message
        assert "every 3" in message


requires_automodel = pytest.mark.skipif(
    importlib.util.find_spec("nemo_automodel") is None, reason="AutoModel is not installed"
)
requires_turbo = pytest.mark.skipif(
    importlib.util.find_spec("primus_turbo") is None, reason="Primus-Turbo is not installed"
)


@requires_turbo
def test_the_listed_turbo_attention_ops_are_registered():
    """A rename in Primus-Turbo would otherwise leave the save set without them, and
    selective AC would quietly go back to recomputing the attention forward."""
    import primus_turbo.pytorch.ops  # noqa: F401  (registers the ops)

    assert [name for name in ac.TURBO_ATTENTION_FORWARD_OPS if ac._resolve_op(name) is None] == []


@requires_automodel
class TestUpstreamHelpers:
    """The same calls against AutoModel's real helpers, on a CPU model."""

    @staticmethod
    def model():
        import torch.nn as nn

        class TwoLists(nn.Module):
            def __init__(self):
                super().__init__()
                self.dual = nn.ModuleList(nn.Linear(4, 4) for _ in range(2))
                self.single = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))

        return TwoLists()

    @staticmethod
    def run_backward(model):
        import torch

        x = torch.randn(2, 4, requires_grad=True)
        for block in [*model.dual, *model.single]:
            x = block(x)
        x.sum().backward()

    @staticmethod
    def wrapped(model):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointWrapper,
        )

        return [isinstance(b, CheckpointWrapper) for b in [*model.dual, *model.single]]

    def test_full_with_stride_wraps_in_place(self):
        model = self.model()
        mode, count = ac.apply(
            ac.upstream_helpers(), model, ("dual", "single"), True, stride=2, log_prefix="[t]"
        )
        assert (mode, count) == (ac.MODE_FULL, 3)
        assert self.wrapped(model) == [True, False, True, False, True]
        self.run_backward(model)

    def test_selective_wraps_every_block(self):
        model = self.model()
        mode, count = ac.apply(
            ac.upstream_helpers(), model, ("dual", "single"), "selective", log_prefix="[t]"
        )
        assert (mode, count) == (ac.MODE_SELECTIVE, 5)
        assert all(self.wrapped(model))
        self.run_backward(model)

    def test_reapplying_full_does_not_nest(self):
        model = self.model()
        ac.apply(ac.upstream_helpers(), model, ("dual", "single"), True, log_prefix="[t]")
        ac.apply(ac.upstream_helpers(), model, ("dual", "single"), True, log_prefix="[t]")
        for block in [*model.dual, *model.single]:
            assert not self.wrapped_twice(block)

    @staticmethod
    def wrapped_twice(block):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointWrapper,
        )

        return isinstance(getattr(block, "_checkpoint_wrapped_module", None), CheckpointWrapper)

    def test_lists_inside_a_module_dict_are_wrapped_in_place(self):
        import torch.nn as nn
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointWrapper,
        )

        model = nn.Module()
        model.modes = nn.ModuleDict(
            {
                "image": nn.ModuleList(nn.Linear(4, 4) for _ in range(2)),
                "image_cond": nn.ModuleList(nn.Linear(4, 4) for _ in range(1)),
            }
        )
        mode, count = ac.apply(
            ac.upstream_helpers(),
            model,
            ("modes.image", "modes.image_cond"),
            True,
            log_prefix="[t]",
        )
        assert (mode, count) == (ac.MODE_FULL, 3)
        blocks = [*model.modes["image"], *model.modes["image_cond"]]
        assert all(isinstance(b, CheckpointWrapper) for b in blocks)


_OP_CALLS = []
_OP_NAME = "primus_ac_test.double.default"


def _counting_op():
    """A custom op standing in for Turbo's attention forward; counts its executions."""
    import torch

    try:
        return torch.ops.primus_ac_test.double
    except AttributeError:
        pass

    @torch.library.custom_op("primus_ac_test::double", mutates_args=())
    def double(x: torch.Tensor) -> torch.Tensor:
        _OP_CALLS.append(1)
        return x * 2

    double.register_autograd(lambda ctx, grad: grad * 2)
    return torch.ops.primus_ac_test.double


@requires_automodel
class TestSelectiveKeepsAttention:
    """Selective AC must keep a listed custom op's output instead of rerunning it.

    The op stands in for Turbo's attention forward: unlisted, AutoModel's policy
    runs it again in the backward, which for attention is a whole extra forward.
    """

    @pytest.fixture(autouse=True)
    def restore_save_set(self, monkeypatch):
        helpers = ac.upstream_helpers()
        monkeypatch.setattr(helpers, "_SELECTIVE_AC_MUST_SAVE_OPS", helpers._SELECTIVE_AC_MUST_SAVE_OPS)

    @staticmethod
    def executions(save):
        import torch
        import torch.nn as nn

        op = _counting_op()

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 4)

            def forward(self, x):
                return self.b(op(self.a(x)))

        model = nn.Module()
        model.blocks = nn.ModuleList(Block() for _ in range(3))
        helpers = ac.upstream_helpers()
        if save:
            assert ac.save_attention_under_selective_ac(helpers, (_OP_NAME,)) == [_OP_NAME]
        ac.apply(helpers, model, ("blocks",), "selective", log_prefix="[t]")
        x = torch.randn(2, 4, requires_grad=True)
        _OP_CALLS.clear()
        for block in model.blocks:
            x = block(x)
        x.sum().backward()
        return len(_OP_CALLS)

    def test_unlisted_it_runs_again_in_the_backward(self):
        assert self.executions(save=False) == 6

    def test_listed_it_runs_once(self):
        assert self.executions(save=True) == 3

    def test_unregistered_names_are_skipped(self):
        helpers = ac.upstream_helpers()
        before = helpers._SELECTIVE_AC_MUST_SAVE_OPS
        assert ac.save_attention_under_selective_ac(helpers, ("primus_ac_test.no_such_op.default",)) == []
        assert helpers._SELECTIVE_AC_MUST_SAVE_OPS == before


def _in_thread(fn):
    """Run ``fn`` on a new thread (which starts with no compile config overrides) and return its result.

    ``fn`` returns what it saw; the assertions stay on the calling thread.
    """
    import threading

    out = {}

    def run():
        try:
            out["value"] = fn()
        except Exception as exc:  # re-raised on the calling thread
            out["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")


def _compiler_config():
    pytest.importorskip("torch")
    import torch.compiler.config as compiler_config

    if "compile_on_one_rank" not in compiler_config._config:
        pytest.skip("this PyTorch build has no torch.compiler.config.compile_on_one_rank")
    return compiler_config


class TestCarriedCompileConfig:
    """The keep policy's recompute runs on autograd's thread; it must see the training thread's compile config
    overrides, or a guard that reads one (e.g. ``compile_on_one_rank`` when tracing a collective) recompiles there.
    """

    def test_overrides_reach_another_thread_and_are_undone_there(self):
        import contextlib

        compiler_config = _compiler_config()
        with compiler_config.patch(compile_on_one_rank=True):
            overrides = ac._compile_config_overrides()
        assert overrides["torch.compiler.config"]["compile_on_one_rank"] is True
        carried = []

        def worker():
            seen = {"before": compiler_config.compile_on_one_rank}
            with ac._with_config_overrides(contextlib.nullcontext(), overrides, on_carry=carried.append):
                seen["inside"] = compiler_config.compile_on_one_rank
            seen["after"] = compiler_config.compile_on_one_rank
            return seen

        assert _in_thread(worker) == {"before": False, "inside": True, "after": False}
        assert len(carried) == 1 and carried[0] >= 1

    def test_nothing_is_patched_on_the_thread_that_already_has_the_overrides(self):
        import contextlib

        compiler_config = _compiler_config()
        carried = []
        with compiler_config.patch(compile_on_one_rank=True):
            overrides = ac._compile_config_overrides()
            with ac._with_config_overrides(contextlib.nullcontext(), overrides, on_carry=carried.append):
                assert compiler_config.compile_on_one_rank is True
            assert compiler_config.compile_on_one_rank is True
        assert carried == []

    def test_an_equal_value_that_is_another_object_is_not_patched_again(self):
        """Reading a list, dict or set entry stores a copy as the thread's override, so the recompute thread's value
        is never the training thread's object; an equal one must not be patched (and counted) at every recompute.
        """
        import contextlib
        import copy
        import importlib

        _compiler_config()
        name, key, default = next(
            (name, key, entry.default)
            for name, entries in ac._compile_config_vars()
            for key, entry in importlib.import_module(name)._config.items()
            if any(k == key for k, _ in entries) and isinstance(entry.default, (list, dict, set))
        )
        module = importlib.import_module(name)
        overrides = {name: {key: copy.deepcopy(default)}}

        def worker():
            carried = []
            with module.patch({key: copy.deepcopy(default)}):
                with ac._with_config_overrides(contextlib.nullcontext(), overrides, on_carry=carried.append):
                    pass
            return carried

        assert _in_thread(worker) == []

    def test_an_inner_context_that_fails_to_enter_leaves_no_override_set(self):
        compiler_config = _compiler_config()
        overrides = {"torch.compiler.config": {"compile_on_one_rank": True}}

        class FailsOnEnter:
            def __enter__(self):
                assert compiler_config.compile_on_one_rank is True
                raise RuntimeError("enter failed")

            def __exit__(self, *exc):
                return False

        def worker():
            try:
                with ac._with_config_overrides(FailsOnEnter(), overrides):
                    pass
            except RuntimeError as exc:
                return str(exc), compiler_config.compile_on_one_rank
            return None, compiler_config.compile_on_one_rank

        assert _in_thread(worker) == ("enter failed", False)

    def test_an_inner_context_that_fails_to_exit_still_undoes_the_overrides(self):
        compiler_config = _compiler_config()
        overrides = {"torch.compiler.config": {"compile_on_one_rank": True}}

        class FailsOnExit:
            def __enter__(self):
                return "inner"

            def __exit__(self, *exc):
                raise RuntimeError("exit failed")

        def worker():
            inside = None
            try:
                with ac._with_config_overrides(FailsOnExit(), overrides) as entered:
                    inside = (entered, compiler_config.compile_on_one_rank)
            except RuntimeError as exc:
                return inside, str(exc), compiler_config.compile_on_one_rank
            return inside, None, compiler_config.compile_on_one_rank

        assert _in_thread(worker) == (("inner", True), "exit failed", False)

    def test_an_on_carry_that_raises_leaves_nothing_set(self):
        """``on_carry`` runs once the recompute context is entered; if it raises (a logging handler, say), the
        recompute's dispatch mode and the overrides must both be gone from the thread."""
        # First, so that the test skips without torch.
        compiler_config = _compiler_config()
        from torch.utils._python_dispatch import is_in_torch_dispatch_mode
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        overrides = {"torch.compiler.config": {"compile_on_one_rank": True}}
        calls = []

        def on_carry(count):
            calls.append((count, compiler_config.compile_on_one_rank, is_in_torch_dispatch_mode()))
            raise RuntimeError("on_carry failed")

        def worker():
            # SAC's own recompute context, as context_fn wraps it.
            _, recompute_ctx = create_selective_checkpoint_contexts(
                lambda *a, **k: CheckpointPolicy.PREFER_RECOMPUTE
            )
            try:
                with ac._with_config_overrides(recompute_ctx, overrides, on_carry=on_carry):
                    pass
            except RuntimeError as exc:
                error = str(exc)
            else:
                error = None
            return error, compiler_config.compile_on_one_rank, is_in_torch_dispatch_mode()

        assert _in_thread(worker) == ("on_carry failed", False, False)
        # on_carry ran once, with the override set and the recompute mode entered
        assert calls == [(1, True, True)]


@pytest.fixture
def stub_tuning():
    """``CachingAutotuner.coordinate_descent_tuning`` replaced by scratch work (a clone and a zero), restored after."""
    pytest.importorskip("torch")
    pytest.importorskip("torch._inductor.runtime.triton_heuristics")
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    ac.uninstall_tuning_outside_checkpoint()
    original = CachingAutotuner.__dict__["coordinate_descent_tuning"]

    def scratch(self, x):
        return x.clone().zero_()

    CachingAutotuner.coordinate_descent_tuning = scratch
    try:
        yield CachingAutotuner, scratch
    finally:
        ac.uninstall_tuning_outside_checkpoint()
        CachingAutotuner.coordinate_descent_tuning = original


class TestTuningOutsideCheckpoint:
    """Inductor's runtime tuning must not reach a selective-checkpoint dispatch mode (its scratch ops would make the
    recompute disagree with the forward), and should leave every other mode alone."""

    @staticmethod
    def _ops_seen_by_selective_checkpointing(autotuner):
        import torch
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            checkpoint,
            create_selective_checkpoint_contexts,
        )

        seen = []

        def policy(ctx, func, *args, **kwargs):
            seen.append(func)
            return CheckpointPolicy.PREFER_RECOMPUTE

        def region(x):
            autotuner.coordinate_descent_tuning(object.__new__(autotuner), x.detach())
            return x.sin()

        x = torch.ones(4, requires_grad=True)
        out = checkpoint(
            region, x, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(policy)
        )
        out.sum().backward()
        return set(seen)

    def test_tuning_is_hidden_from_selective_checkpointing(self, stub_tuning):
        import torch

        autotuner, _ = stub_tuning
        scratch_ops = {torch.ops.aten.clone.default, torch.ops.aten.zero_.default}
        assert scratch_ops <= self._ops_seen_by_selective_checkpointing(autotuner), "the stub must reach SAC"
        assert ac.install_tuning_outside_checkpoint() is True
        seen = self._ops_seen_by_selective_checkpointing(autotuner)
        assert not scratch_ops & seen
        assert torch.ops.aten.sin.default in seen, "the region's own ops still reach SAC"

    def test_tuning_outside_a_selective_checkpoint_is_left_alone(self, stub_tuning):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        autotuner, _ = stub_tuning

        class Recorder(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.seen = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.seen.append(func)
                return func(*args, **(kwargs or {}))

        assert ac.install_tuning_outside_checkpoint() is True
        with Recorder() as recorder:
            autotuner.coordinate_descent_tuning(object.__new__(autotuner), torch.ones(4))
        assert torch.ops.aten.zero_.default in recorder.seen

    def test_install_wraps_once_and_uninstall_restores(self, stub_tuning):
        autotuner, scratch = stub_tuning
        before = {name: autotuner.__dict__.get(name) for name in ac._TUNING_METHODS}
        assert ac.install_tuning_outside_checkpoint() is True
        wrapped = autotuner.__dict__["coordinate_descent_tuning"]
        assert (
            wrapped is not scratch and wrapped.__wrapped__ is scratch and wrapped.__name__ == scratch.__name__
        )
        assert ac.install_tuning_outside_checkpoint() is True
        assert (
            autotuner.__dict__["coordinate_descent_tuning"] is wrapped
        ), "a second install must not wrap again"
        ac.uninstall_tuning_outside_checkpoint()
        assert {name: autotuner.__dict__.get(name) for name in ac._TUNING_METHODS} == before


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
