###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for ``validate_args_patches.py``.

Verifies:
  1. Base wrapper installs correctly and invokes both original + ROCm validation.
  2. Source-modification patches (pipeline_split, fp4) rewrite validate_args as expected.
  3. Patches compose: base wrapper + source-mod work together end-to-end.
"""

import linecache
import types
from types import SimpleNamespace

import pytest

from primus.core.patches.context import PatchContext

# ---------------------------------------------------------------------------
# Fake megatron modules
# ---------------------------------------------------------------------------

_FAKE_VALIDATE_FILE = "<fake_validate_args>"
_FAKE_VALIDATE_SOURCE = '''\
def validate_args(args, defaults={}):
    """Minimal fake validate_args with the two code paths we patch."""
    if args.decoder_first_pipeline_num_layers is None and args.decoder_last_pipeline_num_layers is None:
        args._entered_pipeline_split_block = True
    else:
        args._entered_pipeline_split_block = False

    if getattr(args, "fp4", False):
        raise ValueError("--fp4-format requires Transformer Engine >= 2.7.0.dev0 for NVFP4BlockScaling support.")

    assert not (
        args.cross_entropy_loss_fusion and args.cross_entropy_fusion_impl == 'te'
    ), "Transformer Engine cross entropy loss fusion is disabled due to stability issues."

    args._validate_args_called = True
'''

# Register with linecache so inspect.getsource works on exec'd functions.
linecache.cache[_FAKE_VALIDATE_FILE] = (
    len(_FAKE_VALIDATE_SOURCE),
    None,
    _FAKE_VALIDATE_SOURCE.splitlines(True),
    _FAKE_VALIDATE_FILE,
)


def _install_fake_megatron(monkeypatch: pytest.MonkeyPatch):
    """Create fake ``megatron.*`` modules sufficient for validate_args patches.

    Includes ``megatron.core.parallel_state`` and ``megatron.training.global_vars``
    so that transitive imports from ``primus.backends.megatron.patches.args.rocm_arg_validation`` succeed.
    """
    import sys

    megatron_mod = types.ModuleType("megatron")
    megatron_mod.__path__ = []

    training_pkg = types.ModuleType("megatron.training")
    training_pkg.__path__ = []
    args_mod = types.ModuleType("megatron.training.arguments")
    init_mod = types.ModuleType("megatron.training.initialize")
    global_vars_mod = types.ModuleType("megatron.training.global_vars")
    global_vars_mod.get_args = lambda: None

    core_pkg = types.ModuleType("megatron.core")
    core_pkg.__path__ = []
    parallel_state_mod = types.ModuleType("megatron.core.parallel_state")

    ns = {}
    exec(compile(_FAKE_VALIDATE_SOURCE, _FAKE_VALIDATE_FILE, "exec"), ns)
    fake_validate = ns["validate_args"]
    fake_validate.__globals__.update({"__builtins__": __builtins__})

    args_mod.validate_args = fake_validate
    init_mod.validate_args = fake_validate

    training_pkg.arguments = args_mod
    training_pkg.initialize = init_mod
    training_pkg.global_vars = global_vars_mod
    megatron_mod.training = training_pkg
    megatron_mod.core = core_pkg
    core_pkg.parallel_state = parallel_state_mod

    fake_modules = {
        "megatron": megatron_mod,
        "megatron.training": training_pkg,
        "megatron.training.arguments": args_mod,
        "megatron.training.initialize": init_mod,
        "megatron.training.global_vars": global_vars_mod,
        "megatron.core": core_pkg,
        "megatron.core.parallel_state": parallel_state_mod,
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    return args_mod, init_mod


def _silence_logging(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "primus.backends.megatron.patches.args.validate_args_patches.log_rank_0",
        lambda *a, **k: None,
    )


def _make_ctx():
    return PatchContext(backend="megatron", phase="before_train")


def _make_args(**overrides):
    """Build a minimal args namespace that satisfies both validate_args and validate_args_on_rocm."""
    defaults = dict(
        deterministic_mode=False,
        fp8=False,
        fp4=False,
        fp8_recipe=None,
        fp4_recipe=None,
        fp4_use_native_te_autocast=False,
        transformer_impl="transformer_engine",
        use_turbo_gemm=False,
        dump_pp_data=False,
        pipeline_model_parallel_size=1,
        turbo_sync_free_moe_stage=0,
        enable_primus_turbo=False,
        moe_use_legacy_grouped_gemm=False,
        use_turbo_deepep=False,
        decoder_first_pipeline_num_layers=None,
        decoder_last_pipeline_num_layers=None,
        decoder_pipeline_manual_split_list=None,
        cross_entropy_loss_fusion=False,
        cross_entropy_fusion_impl="native",
        _validate_args_called=False,
        _entered_pipeline_split_block=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBaseValidateArgsPatch:
    """Tests for the unconditional ``patch_validate_args`` wrapper."""

    def test_wraps_validate_args_on_both_modules(self, monkeypatch):
        args_mod, init_mod = _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: setattr(args, "_rocm_validated", True),
        )

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
        )

        original = args_mod.validate_args
        patch_validate_args(_make_ctx())

        assert args_mod.validate_args is not original
        assert init_mod.validate_args is args_mod.validate_args

    def test_calls_original_and_rocm_validation(self, monkeypatch):
        _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: setattr(args, "_rocm_validated", True),
        )

        import megatron.training.arguments as megatron_args

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
        )

        patch_validate_args(_make_ctx())

        args = _make_args()
        result = megatron_args.validate_args(args)

        assert args._validate_args_called is True
        assert args._rocm_validated is True
        assert result is args

    def test_stores_original_on_module(self, monkeypatch):
        args_mod, _ = _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: None,
        )

        original = args_mod.validate_args

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
        )

        patch_validate_args(_make_ctx())

        assert args_mod._primus_original_validate_args is original


class TestPipelineSplitPatch:
    """Tests for ``patch_validate_args_pipeline_split``."""

    def _apply_base_and_split(self, monkeypatch):
        _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: None,
        )

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
            patch_validate_args_pipeline_split,
        )

        ctx = _make_ctx()
        patch_validate_args(ctx)
        patch_validate_args_pipeline_split(ctx)

    def test_skips_pipeline_block_when_manual_split_set(self, monkeypatch):
        self._apply_base_and_split(monkeypatch)
        import megatron.training.arguments as megatron_args

        args = _make_args(decoder_pipeline_manual_split_list=[4, 4])
        megatron_args.validate_args(args)

        assert args._entered_pipeline_split_block is False
        assert args._validate_args_called is True

    def test_enters_pipeline_block_when_manual_split_none(self, monkeypatch):
        self._apply_base_and_split(monkeypatch)
        import megatron.training.arguments as megatron_args

        args = _make_args(decoder_pipeline_manual_split_list=None)
        megatron_args.validate_args(args)

        assert args._entered_pipeline_split_block is True


class TestFp4Patch:
    """Tests for ``patch_validate_args_fp4``."""

    def _apply_base_and_fp4(self, monkeypatch):
        _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: None,
        )

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
            patch_validate_args_fp4,
        )

        ctx = _make_ctx()
        patch_validate_args(ctx)
        patch_validate_args_fp4(ctx)

    def test_fp4_no_longer_raises(self, monkeypatch):
        self._apply_base_and_fp4(monkeypatch)
        import megatron.training.arguments as megatron_args

        args = _make_args(fp4=True)
        megatron_args.validate_args(args)

        assert args._validate_args_called is True

    def test_fp4_false_still_works(self, monkeypatch):
        self._apply_base_and_fp4(monkeypatch)
        import megatron.training.arguments as megatron_args

        args = _make_args(fp4=False)
        megatron_args.validate_args(args)

        assert args._validate_args_called is True

    def test_without_patch_fp4_raises(self, monkeypatch):
        """Baseline: without the fp4 patch, fp4=True raises ValueError."""
        _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: None,
        )

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
        )

        patch_validate_args(_make_ctx())

        import megatron.training.arguments as megatron_args

        args = _make_args(fp4=True)
        with pytest.raises(ValueError, match="--fp4-format requires Transformer Engine"):
            megatron_args.validate_args(args)


class TestEndToEnd:
    """Verify that base + source-mod patches compose correctly."""

    def test_pipeline_split_and_rocm_validation(self, monkeypatch):
        _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)

        rocm_calls = []
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: rocm_calls.append(True),
        )

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
            patch_validate_args_pipeline_split,
        )

        ctx = _make_ctx()
        patch_validate_args(ctx)
        patch_validate_args_pipeline_split(ctx)

        import megatron.training.arguments as megatron_args

        args = _make_args(decoder_pipeline_manual_split_list=[4, 4])
        result = megatron_args.validate_args(args)

        assert args._entered_pipeline_split_block is False
        assert args._validate_args_called is True
        assert len(rocm_calls) == 1
        assert result is args

    def test_source_patches_stack(self, monkeypatch):
        """A source patch applied after another one still finds its fragment (MXFP4 with TE CE)."""
        _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        monkeypatch.setattr(
            "primus.backends.megatron.patches.args.rocm_arg_validation.validate_args_on_rocm",
            lambda args: None,
        )

        from primus.backends.megatron.patches.args.validate_args_patches import (
            patch_validate_args,
            patch_validate_args_fp4,
            patch_validate_args_pipeline_split,
            patch_validate_args_te_cross_entropy,
        )

        ctx = _make_ctx()
        patch_validate_args(ctx)
        patch_validate_args_pipeline_split(ctx)
        patch_validate_args_fp4(ctx)
        patch_validate_args_te_cross_entropy(ctx)

        import megatron.training.arguments as megatron_args

        args = _make_args(
            fp4=True,
            decoder_pipeline_manual_split_list=[4, 4],
            cross_entropy_loss_fusion=True,
            cross_entropy_fusion_impl="te",
        )
        megatron_args.validate_args(args)

        assert args._entered_pipeline_split_block is False
        assert args._validate_args_called is True


class TestFp4NativeTeAutocastTurboGemmGuard:
    """``validate_args_on_rocm`` rejects TE-native FP4 autocast + Turbo GEMM linears.

    The TE-native autocast never sets ``PRIMUS_TURBO_FP4_ENABLED``, which is the
    only signal ``PrimusTurboLinear`` consults, so the combination would silently
    run BF16 GEMMs instead of FP4.
    """

    def _validate(self, monkeypatch, **overrides):
        _install_fake_megatron(monkeypatch)

        from primus.backends.megatron.patches.args.rocm_arg_validation import (
            validate_args_on_rocm,
        )

        validate_args_on_rocm(_make_args(**overrides))

    def test_rejects_native_te_autocast_with_turbo_gemm(self, monkeypatch):
        with pytest.raises(ValueError, match="fp4_use_native_te_autocast"):
            self._validate(
                monkeypatch,
                fp4=True,
                fp4_recipe="mxfp4",
                use_turbo_gemm=True,
                fp4_use_native_te_autocast=True,
            )

    def test_allows_native_te_autocast_without_turbo_gemm(self, monkeypatch):
        """Pure-TE MXFP4: native TE linears honour the TE autocast."""
        self._validate(
            monkeypatch,
            fp4=True,
            fp4_recipe="mxfp4",
            use_turbo_gemm=False,
            fp4_use_native_te_autocast=True,
        )

    def test_allows_turbo_gemm_without_native_te_autocast(self, monkeypatch):
        """Turbo FP4 autocast drives the Turbo linears."""
        self._validate(
            monkeypatch,
            fp4=True,
            fp4_recipe="mxfp4",
            use_turbo_gemm=True,
            fp4_use_native_te_autocast=False,
        )

    def test_allows_both_flags_when_fp4_disabled(self, monkeypatch):
        """Neither autocast is built when FP4 is off, so there is nothing to mismatch."""
        self._validate(
            monkeypatch,
            fp4=False,
            use_turbo_gemm=True,
            fp4_use_native_te_autocast=True,
        )

    def test_allows_local_transformer_impl(self, monkeypatch):
        """Local spec providers quantize inside the module, ignoring the global flag."""
        self._validate(
            monkeypatch,
            fp4=True,
            fp4_recipe="mxfp4",
            use_turbo_gemm=True,
            fp4_use_native_te_autocast=True,
            transformer_impl="local",
        )


def test_validate_args_on_rocm_checks_mxfp8_on_gfx1250(monkeypatch):
    """MXFP8 on gfx1250 without a Primus-Turbo GEMM is refused by the ROCm argument validation."""
    _install_fake_megatron(monkeypatch)

    import primus.core.utils.gpu_arch as gpu_arch
    from primus.backends.megatron.patches.args.rocm_arg_validation import (
        validate_args_on_rocm,
    )

    monkeypatch.setattr(gpu_arch, "is_gfx1250", lambda: True)
    monkeypatch.setenv("NVTE_ROCM_ENABLE_MXFP8", "1")
    with pytest.raises(ValueError, match="fp8_recipe=mxfp8 on gfx1250"):
        validate_args_on_rocm(_make_args(fp8="e4m3", fp8_recipe="mxfp8"))


def _install_reference_patch_targets(monkeypatch, *, lr_patched=True, wd_patched=True, nemo_patched=False):
    """Fake the Megatron modules the warmup and weight-decay patches rewrite, then run the real patches.

    A patch left out (``*_patched=False``) leaves Megatron's own function in place, which is what a
    patch that failed to install leaves behind: ``run_patches`` only logs its exception. The nemo
    warmup replaces the same ``get_lr`` as the reference warmup and is never installed with it, so it
    is off unless asked for.
    """
    import sys

    from primus.backends.megatron.patches import lr_schedule_patches as lsp
    from primus.backends.megatron.patches import reference_weight_decay_patches as rwd

    class OptimizerParamScheduler:
        def get_lr(self, param_group):
            return 0.0

    stock_overrides = lambda config: {"skip": {"wd_mult": 0.0}}  # noqa: E731
    scheduler_mod = types.ModuleType("megatron.core.optimizer_param_scheduler")
    scheduler_mod.OptimizerParamScheduler = OptimizerParamScheduler
    optimizer_mod = types.ModuleType("megatron.core.optimizer")
    optimizer_mod.get_standard_config_overrides = stock_overrides
    training_mod = types.ModuleType("megatron.training.training")
    training_mod.get_standard_config_overrides = stock_overrides
    for name, mod in (
        ("megatron.core.optimizer_param_scheduler", scheduler_mod),
        ("megatron.core.optimizer", optimizer_mod),
        ("megatron.training.training", training_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr(sys.modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1], mod, raising=False)

    params = SimpleNamespace(nemo_aligned_lr_warmup=False)
    ctx = PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"backend_args": params, "module_config": SimpleNamespace(params=params)},
    )
    monkeypatch.setattr(lsp, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(rwd, "log_rank_0", lambda *a, **k: None)
    if lr_patched:
        lsp.patch_reference_lr_warmup(ctx)
    if nemo_patched:
        lsp.patch_nemo_aligned_lr_warmup(ctx)
    if wd_patched:
        rwd.patch_reference_weight_decay(ctx)
    return SimpleNamespace(scheduler=scheduler_mod, optimizer=optimizer_mod, training=training_mod)


def _validate_through_the_wrapper(
    monkeypatch, *, lr_patched=True, wd_patched=True, nemo_patched=False, **overrides
):
    """Megatron's ``validate_args`` as a launch calls it, after the patches ran (or did not)."""
    _install_fake_megatron(monkeypatch)
    _silence_logging(monkeypatch)
    _install_reference_patch_targets(
        monkeypatch, lr_patched=lr_patched, wd_patched=wd_patched, nemo_patched=nemo_patched
    )

    import megatron.training.arguments as megatron_args

    from primus.backends.megatron.patches.args.validate_args_patches import (
        patch_validate_args,
    )

    patch_validate_args(_make_ctx())
    return megatron_args.validate_args(_make_args(**overrides))


def _assert_names_both_causes(refusal, patch_id):
    """The install refusals cover a patch that failed and one that never ran (left out of PRIMUS_PATCHES)."""
    message = str(refusal)
    assert f"the patch {patch_id} did not install" in message
    # it failed: run_patches only logs that
    assert "patch failures are only logged: look for its failure in the log" in message
    # it did not run: the allow-list, and where its ids show in the log
    assert "it did not run (PRIMUS_PATCHES is an allow-list" in message
    assert f"check that it lists {patch_id}" in message
    assert "enabled_ids= in the '[Patch] Executing patches' line" in message


class TestReferenceLrWarmupGuard:
    """``reference_lr_warmup`` refusals must stop the run, which only the argument validation can.

    ``run_patches`` logs a patch's exception and goes on, so a refusal raised inside the
    warmup patch left the run training on the other formula. These tests go through the
    wrapped ``validate_args``, the path a real launch takes.
    """

    def _validate(self, monkeypatch, **overrides):
        # a run that has a warmup, unless the test says otherwise
        overrides = {"lr_warmup_iters": 10, **overrides}
        return _validate_through_the_wrapper(monkeypatch, **overrides)

    def test_refused_together_with_the_nemo_warmup(self, monkeypatch):
        with pytest.raises(ValueError, match="mutually exclusive"):
            self._validate(monkeypatch, reference_lr_warmup=True, nemo_aligned_lr_warmup=True)

    def test_refused_with_batch_size_rampup(self, monkeypatch):
        with pytest.raises(ValueError, match="rampup_batch_size"):
            self._validate(monkeypatch, reference_lr_warmup=True, rampup_batch_size=["64", "64", "1000"])

    @pytest.mark.parametrize("lr_warmup_init", [1e-6, 0.1])
    def test_refused_with_a_warmup_that_does_not_start_at_zero(self, monkeypatch, lr_warmup_init):
        with pytest.raises(ValueError, match="lr_warmup_init"):
            self._validate(monkeypatch, reference_lr_warmup=True, lr_warmup_init=lr_warmup_init)

    @pytest.mark.parametrize(
        "settings",
        [
            {},
            {"lr_warmup_fraction": None},
            {"lr_warmup_fraction": 0.0},
            {"lr_warmup_fraction": 0},
            {"lr_warmup_iters": 0, "lr_warmup_samples": 0, "lr_warmup_fraction": None},
            # Megatron does not reject a negative count; the scheduler's warmup is then empty as well
            {"lr_warmup_iters": -5},
            {"lr_warmup_samples": -8},
            {"lr_warmup_fraction": -0.1},
        ],
        ids=[
            "defaults",
            "null fraction",
            "zero fraction",
            "zero int fraction",
            "all zero",
            "negative iterations",
            "negative samples",
            "negative fraction",
        ],
    )
    def test_refused_when_no_warmup_is_configured(self, monkeypatch, settings):
        """Nothing for the patch to replace: the scheduler's warmup branch would never run."""
        with pytest.raises(ValueError, match="needs a warmup"):
            self._validate(monkeypatch, reference_lr_warmup=True, **{"lr_warmup_iters": 0, **settings})

    @pytest.mark.parametrize(
        "settings",
        [
            {"lr_warmup_iters": 800},
            {"lr_warmup_iters": 0, "lr_warmup_samples": 8192},
            {"lr_warmup_iters": 0, "lr_warmup_fraction": 0.05},
            {"lr_warmup_iters": 0, "lr_warmup_samples": 0, "lr_warmup_fraction": 0.05},
        ],
        ids=["iterations", "samples", "fraction", "fraction with zeros"],
    )
    def test_accepted_with_any_one_warmup_setting(self, monkeypatch, settings):
        args = self._validate(monkeypatch, reference_lr_warmup=True, **settings)
        assert args._validate_args_called is True

    def test_accepted_on_its_own(self, monkeypatch):
        args = self._validate(
            monkeypatch,
            reference_lr_warmup=True,
            nemo_aligned_lr_warmup=False,
            rampup_batch_size=None,
            lr_warmup_init=0.0,
        )
        assert args._validate_args_called is True

    @pytest.mark.parametrize(
        "overrides",
        [
            {"nemo_aligned_lr_warmup": True},
            {"rampup_batch_size": ["64", "64", "1000"]},
            {"lr_warmup_init": 0.1},
            {"lr_warmup_iters": 0},
        ],
    )
    def test_the_other_warmups_are_untouched_when_the_key_is_off(self, monkeypatch, overrides):
        # a run with the nemo warmup has that patch installed, not the reference one
        nemo = overrides.get("nemo_aligned_lr_warmup", False)
        args = self._validate(
            monkeypatch, lr_patched=not nemo, nemo_patched=nemo, reference_lr_warmup=False, **overrides
        )
        assert args._validate_args_called is True

    def test_refused_when_its_patch_did_not_install(self, monkeypatch):
        """A failed install is only logged; without this the run would train on the stock warmup."""
        with pytest.raises(
            RuntimeError, match="megatron.lr_schedule.reference_warmup did not install"
        ) as err:
            self._validate(monkeypatch, lr_patched=False, reference_lr_warmup=True)
        _assert_names_both_causes(err.value, "megatron.lr_schedule.reference_warmup")

    def test_accepted_once_its_patch_has_installed(self, monkeypatch):
        args = self._validate(monkeypatch, lr_patched=True, reference_lr_warmup=True)
        assert args._validate_args_called is True

    def test_the_install_check_is_off_with_the_key_off(self, monkeypatch):
        args = self._validate(monkeypatch, lr_patched=False, reference_lr_warmup=False)
        assert args._validate_args_called is True

    def test_the_other_refusals_come_first(self, monkeypatch):
        """A config error is reported as one, not as a failed install."""
        with pytest.raises(ValueError, match="rampup_batch_size"):
            self._validate(
                monkeypatch,
                lr_patched=False,
                reference_lr_warmup=True,
                rampup_batch_size=["64", "64", "1000"],
            )


class TestNemoAlignedLrWarmupGuard:
    """``nemo_aligned_lr_warmup`` must not run on without its patch: a failed install is only logged."""

    def test_refused_when_its_patch_did_not_install(self, monkeypatch):
        """Without this the run would train on Megatron's stock warmup and the key would do nothing."""
        with pytest.raises(RuntimeError, match="megatron.lr_schedule.nemo_aligned did not install") as err:
            _validate_through_the_wrapper(
                monkeypatch, lr_patched=False, nemo_patched=False, nemo_aligned_lr_warmup=True
            )
        _assert_names_both_causes(err.value, "megatron.lr_schedule.nemo_aligned")

    def test_refused_when_get_lr_is_the_reference_warmup_instead(self, monkeypatch):
        """Another warmup's get_lr in place is not the nemo patch's install."""
        with pytest.raises(RuntimeError, match="megatron.lr_schedule.nemo_aligned did not install") as err:
            _validate_through_the_wrapper(
                monkeypatch, lr_patched=True, nemo_patched=False, nemo_aligned_lr_warmup=True
            )
        _assert_names_both_causes(err.value, "megatron.lr_schedule.nemo_aligned")

    def test_accepted_once_its_patch_has_installed(self, monkeypatch):
        args = _validate_through_the_wrapper(
            monkeypatch, lr_patched=False, nemo_patched=True, nemo_aligned_lr_warmup=True
        )
        assert args._validate_args_called is True

    @pytest.mark.parametrize("overrides", [{"nemo_aligned_lr_warmup": False}, {}], ids=["false", "unset"])
    def test_the_install_check_is_off_with_the_key_off(self, monkeypatch, overrides):
        args = _validate_through_the_wrapper(monkeypatch, lr_patched=False, nemo_patched=False, **overrides)
        assert args._validate_args_called is True

    @pytest.mark.parametrize("nemo_patched", [False, True], ids=["nemo not installed", "nemo installed"])
    def test_both_keys_are_still_refused_together_whatever_installed(self, monkeypatch, nemo_patched):
        """A config error is reported as one, not as a failed install."""
        with pytest.raises(ValueError, match="mutually exclusive"):
            _validate_through_the_wrapper(
                monkeypatch,
                lr_patched=False,
                nemo_patched=nemo_patched,
                lr_warmup_iters=10,
                reference_lr_warmup=True,
                nemo_aligned_lr_warmup=True,
            )


class TestReferenceWeightDecayGuard:
    """``reference_weight_decay`` must not run on without its wrapper, whose guard against a no-op lives in it."""

    def test_refused_when_its_patch_did_not_install(self, monkeypatch):
        with pytest.raises(
            RuntimeError, match="megatron.optimizer.reference_weight_decay did not install"
        ) as err:
            _validate_through_the_wrapper(monkeypatch, wd_patched=False, reference_weight_decay=True)
        # both places Megatron reads the function through are named
        assert "megatron.training.training.get_standard_config_overrides" in str(err.value)
        assert "megatron.core.optimizer.get_standard_config_overrides" in str(err.value)
        # two bindings: "are", and each is not the wrapper
        assert "are not the reference weight-decay wrapper" in str(err.value)
        _assert_names_both_causes(err.value, "megatron.optimizer.reference_weight_decay")

    @staticmethod
    def _validate_directly():
        from primus.backends.megatron.patches.args.rocm_arg_validation import (
            validate_reference_weight_decay,
        )

        validate_reference_weight_decay(SimpleNamespace(reference_weight_decay=True))

    def test_refused_when_only_one_binding_holds_the_wrapper(self, monkeypatch):
        """training.py reads the function by name and core.optimizer through its module: both must change."""
        _install_fake_megatron(monkeypatch)
        targets = _install_reference_patch_targets(monkeypatch, wd_patched=True)
        self._validate_directly()  # both bindings rewritten: accepted

        targets.optimizer.get_standard_config_overrides = lambda config: {}
        with pytest.raises(RuntimeError, match="did not install") as err:
            self._validate_directly()
        assert "megatron.core.optimizer.get_standard_config_overrides" in str(err.value)
        assert "megatron.training.training.get_standard_config_overrides" not in str(err.value)
        # one binding: "is"
        assert "get_standard_config_overrides is not the reference weight-decay wrapper" in str(err.value)
        _assert_names_both_causes(err.value, "megatron.optimizer.reference_weight_decay")

    def test_refused_when_megatron_renamed_the_function_and_the_patch_failed(self, monkeypatch):
        """A binding that is gone counts as one without the wrapper; the validator stops the run.

        The patch is installed first, so the validator accepts the run: it is the rename that makes
        it refuse, not a stock function in place. The patch body then raises on the renamed
        modules (``run_patches`` logs that and goes on).
        """
        from primus.backends.megatron.patches import (
            reference_weight_decay_patches as rwd,
        )

        _install_fake_megatron(monkeypatch)
        targets = _install_reference_patch_targets(monkeypatch, wd_patched=True)
        self._validate_directly()  # the wrapper is on both bindings: accepted

        del targets.optimizer.get_standard_config_overrides
        del targets.training.get_standard_config_overrides
        ctx = PatchContext(
            backend="megatron",
            phase="before_train",
            extra={"module_config": SimpleNamespace(params=SimpleNamespace(reference_weight_decay=True))},
        )
        with pytest.raises(AttributeError, match="get_standard_config_overrides"):
            rwd.patch_reference_weight_decay(ctx)

        with pytest.raises(RuntimeError, match="did not install") as err:
            self._validate_directly()
        assert "megatron.training.training.get_standard_config_overrides" in str(err.value)
        assert "megatron.core.optimizer.get_standard_config_overrides" in str(err.value)

    def test_accepted_once_its_patch_has_installed(self, monkeypatch):
        args = _validate_through_the_wrapper(monkeypatch, wd_patched=True, reference_weight_decay=True)
        assert args._validate_args_called is True

    @pytest.mark.parametrize("overrides", [{"reference_weight_decay": False}, {}], ids=["false", "unset"])
    def test_the_install_check_is_off_with_the_key_off(self, monkeypatch, overrides):
        args = _validate_through_the_wrapper(monkeypatch, wd_patched=False, **overrides)
        assert args._validate_args_called is True


class TestPatchLeftOutOfThePatchesAllowList:
    """A patch that never ran gets the install refusal, though no patch failed.

    ``PRIMUS_PATCHES`` is an allow-list. One that keeps ``megatron.validate_args`` but leaves out a
    key's patch leaves Megatron's own function in place, like a patch that failed to install, with
    no failure logged: the ``enabled_ids=`` of the ``[Patch] Executing patches`` line is the trace.
    These tests run the real ``run_patches`` the way a launch does (the runtime passes no
    ``enabled_ids``, so the environment variable is read).
    """

    @pytest.mark.parametrize(
        "overrides, patch_id",
        [
            ({"reference_lr_warmup": True, "lr_warmup_iters": 10}, "megatron.lr_schedule.reference_warmup"),
            ({"nemo_aligned_lr_warmup": True}, "megatron.lr_schedule.nemo_aligned"),
            ({"reference_weight_decay": True}, "megatron.optimizer.reference_weight_decay"),
        ],
        ids=["reference_lr_warmup", "nemo_aligned_lr_warmup", "reference_weight_decay"],
    )
    def test_the_refusal_names_the_allow_list_and_no_patch_failed(self, monkeypatch, overrides, patch_id):
        from primus.core.patches.patch_registry import PatchRegistry
        from primus.core.patches.patch_runner import run_patches

        _install_fake_megatron(monkeypatch)
        _silence_logging(monkeypatch)
        _install_reference_patch_targets(monkeypatch, lr_patched=False, wd_patched=False)
        logged, failures = [], []
        monkeypatch.setattr("primus.core.patches.patch_runner.log_rank_0", logged.append)
        monkeypatch.setattr("primus.core.patches.patch_runner.error_rank_0", failures.append)
        monkeypatch.setenv("PRIMUS_PATCHES", "megatron.validate_args")

        assert PatchRegistry.get(patch_id) is not None  # registered, and it would apply with the key set
        params = SimpleNamespace(**overrides)
        applied = run_patches(
            backend="megatron",
            phase="before_train",
            extra={"backend_args": params, "module_config": SimpleNamespace(params=params)},
        )
        assert applied == 1  # only the validate_args wrapper
        assert failures == []  # the key's patch did not fail: it never ran
        executing = [line for line in logged if "Executing patches" in line]
        assert len(executing) == 1 and "enabled_ids=['megatron.validate_args']" in executing[0]

        import megatron.training.arguments as megatron_args

        with pytest.raises(RuntimeError, match=f"{patch_id} did not install") as err:
            megatron_args.validate_args(_make_args(**overrides))
        _assert_names_both_causes(err.value, patch_id)
