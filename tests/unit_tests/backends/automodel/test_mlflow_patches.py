###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the AutoModel MLflow patch.

A real tracking run needs a GPU, a recipe and a server, so what is worth testing
here is everything that fails quietly or dangerously: an environment filter that
lets a credential through, a patch that tracks a run nobody asked to track, a
config section leaking into AutoModel, and a crashed run reported as FINISHED.

No torch, MLflow or AutoModel required: ``collect_env_params`` is pure and
``install()`` imports the recipe inside the function, so it runs against
stand-ins here.
"""

import math
import os
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from primus.backends.automodel import options
from primus.backends.automodel.argument_builder import strip_primus_keys
from primus.backends.automodel.patches import mlflow_patches
from primus.backends.automodel.patches.mlflow_patches import collect_env_params
from primus.core.patches import PatchContext
from primus.core.patches.patch_registry import PatchRegistry
from primus.tools.metrics.automodel_log import (
    WARMUP_SKIP,
    compute_averages,
    parse_log_file,
)


def offsets_for(path, offset):
    """Offsets dict in the shape the patch uses: keyed by (device, inode).

    Hand-built here because these tests exercise one file at a chosen offset
    rather than a real snapshot. The key is identity, not name, so an offset
    survives loguru renaming the file during rotation.
    """
    stat = os.stat(path)
    return {(stat.st_dev, stat.st_ino): offset}


class TestEnvAllowList:
    """The filter that decides what leaves the machine.

    These are the tests that justify the allow-list. The Megatron path filters
    os.environ by name against /(TOKEN|SECRET|KEY)/i, which passes
    MLFLOW_TRACKING_PASSWORD and DATABRICKS_PASSWORD through to the tracking
    server as readable params. Every credential below is obviously fake.
    """

    def test_drops_credentials_a_name_denylist_would_miss(self):
        env = {
            # Neither contains TOKEN, SECRET or KEY: both defeat the Megatron filter.
            "MLFLOW_TRACKING_PASSWORD": "not-a-real-password",
            "DATABRICKS_PASSWORD": "also-not-real",
            # These the deny-list would have caught; they must still go.
            "DATABRICKS_TOKEN": "dapi-fake-value-for-testing-only",
            "AWS_SECRET_ACCESS_KEY": "fake/secret/for/testing",
            # Not a credential, but not on the allow-list either.
            "DATABRICKS_HOST": "https://example.invalid",
        }
        assert collect_env_params(environ=env) == {}

    def test_keeps_the_provenance_we_actually_want(self):
        env = {
            "ROCM_VERSION": "7.1.0",
            "PRIMUS_IMAGE_DIGEST": "sha256:abc",
            "NCCL_DEBUG": "INFO",
            "HIP_VISIBLE_DEVICES": "0,1,2,3",
            "WORLD_SIZE": "8",
            "SLURM_NODELIST": "node[01-04]",
        }
        got = collect_env_params(environ=env)
        assert got == {
            "env__ROCM_VERSION": "7.1.0",
            "env__PRIMUS_IMAGE_DIGEST": "sha256:abc",
            "env__NCCL_DEBUG": "INFO",
            "env__HIP_VISIBLE_DEVICES": "0,1,2,3",
            "env__WORLD_SIZE": "8",
            "env__SLURM_NODELIST": "node[01-04]",
        }

    def test_unlisted_names_are_dropped_rather_than_inspected(self):
        """The allow-list property: an unknown variable never reaches the value check.

        This is the difference from a deny-list. A variable nobody anticipated
        is dropped because it was not named, not because it looked suspicious.
        """
        env = {"SOME_NEW_INTERNAL_VAR": "harmless", "HOME": "/home/someone"}
        assert collect_env_params(environ=env) == {}

    def test_entropy_backstop_catches_a_credential_in_an_allowed_name(self):
        """A token stuffed into an allowed PRIMUS_* name is still dropped."""
        env = {"PRIMUS_SESSION": "aZ3kQ9mP2xR7vL4nB8tY6wS1dF5gH0jK"}
        assert collect_env_params(environ=env) == {}

    def test_entropy_backstop_does_not_eat_ordinary_long_values(self):
        """Entropy alone cannot do this job, which is why value *shape* gates it.

        Measured: this path scores 4.42 bits/char, higher than a real 20-char
        Databricks PAT at 4.13. A pure entropy threshold that catches the token
        also drops the path. Structured values (containing "/", ":",
        ".") never reach the entropy test at all.
        """
        env = {"PRIMUS_CONFIG_PATH": "/workspace/Primus/examples/automodel/configs/MI355X/diffusion"}
        got = collect_env_params(environ=env)
        assert "env__PRIMUS_CONFIG_PATH" in got

    def test_digests_are_kept_when_the_name_says_digest(self):
        """A SHA is provenance worth having and scores above the entropy floor.

        Without an exemption every commit hash is dropped, so the name is what
        licenses it: COMMIT/DIGEST/SHA and friends.
        """
        sha = "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        for name in ("PRIMUS_COMMIT", "PRIMUS_IMAGE_DIGEST", "PRIMUS_GIT_SHA"):
            assert collect_env_params(environ={name: sha}) == {f"env__{name}": sha}

    def test_lowercase_hex_in_an_ordinary_name_is_dropped(self):
        """The hole a value-only digest rule leaves open.

        A session token or HMAC is lowercase hex as often as a commit hash is,
        so "looks like hex" cannot be the exemption on its own -- it hands
        exactly those through. Both values here are hex and digest-length; only
        the name differs, and only the name should decide.
        """
        token = "3f8a9c2b7d1e4f6a8b0c2d4e6f8a0b1c"  # 32-char, MD5/HMAC-shaped
        assert collect_env_params(environ={"PRIMUS_SESSION": token}) == {}
        # Same value, same shape, a name that claims it is a digest -> kept.
        assert collect_env_params(environ={"PRIMUS_COMMIT": token}) == {"env__PRIMUS_COMMIT": token}

    def test_a_sha_shaped_value_in_a_non_digest_name_is_dropped(self):
        """Even at exactly SHA-1 length, the name still has to agree."""
        sha = "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        assert collect_env_params(environ={"PRIMUS_SESSION": sha}) == {}

    def test_mixed_case_token_of_digest_length_is_still_dropped(self):
        """Mixed case never matches the hex pattern, so entropy decides."""
        env = {"PRIMUS_THING": "aZ3kQ9mP2xR7vL4nB8tY6wS1dF5gH0jKpQ7rT2wX"}
        assert collect_env_params(environ=env) == {}

    def test_secretish_name_dropped_even_when_allow_listed(self):
        """Belt and braces: an allowed prefix plus a credential-shaped name."""
        env = {"PRIMUS_API_KEY": "short", "PRIMUS_AUTH": "short"}
        assert collect_env_params(environ=env) == {}

    def test_the_length_floor_is_a_real_control(self):
        """_ENTROPY_MIN_LEN must bind, not be shadowed by the regex.

        With the length spelled twice -- once as the constant, once as {20,} in
        the pattern -- the regex silently wins and the named constant stops
        controlling anything. Lowering it would change nothing, which reads as a
        knob but is not one.
        """
        assert mlflow_patches._OPAQUE_TOKEN.pattern.endswith("{%d,}$" % mlflow_patches._ENTROPY_MIN_LEN)
        # Exactly at the floor the value is inspected; one short of it is not.
        at_floor = "aZ3kQ9mP2xR7vL4nB8tY"
        assert len(at_floor) == mlflow_patches._ENTROPY_MIN_LEN
        assert mlflow_patches._OPAQUE_TOKEN.match(at_floor)
        assert not mlflow_patches._OPAQUE_TOKEN.match(at_floor[:-1])

    def test_the_name_check_matches_substrings_on_purpose(self):
        """Over-matching is the intended failure direction.

        APIKEY and ACCESSTOKEN carry no separator, so a word-boundary pattern
        would pass them. The price is that PRIMUS_AUTHOR (AUTH) and a name
        containing MONKEY (KEY) are dropped too -- a missing param is visible in
        the UI, a published credential is not. Pinned so a future "tidy-up" to
        word boundaries has to argue with this test.
        """
        for name in ("APIKEY", "ACCESSTOKEN", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"):
            assert mlflow_patches._SECRETISH_NAME.search(name), name
        # Known and accepted over-matches.
        for name in ("PRIMUS_AUTHOR", "MONKEY_PATCH_ENABLED"):
            assert mlflow_patches._SECRETISH_NAME.search(name), name
        # No name on the built-in allow-list is affected.
        for name in mlflow_patches._DEFAULT_ENV_EXACT:
            assert not mlflow_patches._SECRETISH_NAME.search(name), name

    def test_extra_names_extend_the_allow_list(self):
        env = {"MY_SITE_VAR": "value"}
        assert collect_env_params(environ=env) == {}
        got = collect_env_params(environ=env, extra_names=["MY_SITE_VAR"])
        assert got == {"env__MY_SITE_VAR": "value"}

    def test_extra_names_cannot_smuggle_a_credential_past_the_backstop(self):
        """Allow-listing a name does not waive the value check."""
        env = {"MY_SITE_TOKEN": "anything"}
        assert collect_env_params(environ=env, extra_names=["MY_SITE_TOKEN"]) == {}


class TestConfigSections:
    """`mlflow:` must reach AutoModel; `primus_mlflow:` must not."""

    def test_primus_mlflow_is_stripped_before_automodel_sees_it(self):
        cleaned = strip_primus_keys({"primus_mlflow": {"enable": True}, "seed": 42})
        assert "primus_mlflow" not in cleaned
        assert cleaned["seed"] == 42

    def test_mlflow_block_survives_because_automodel_owns_it(self):
        """RecipeConfig.mlflow reads a top-level `mlflow:` block.

        Stripping it would silently disable tracking: the patch runs, cfg.mlflow
        is None, and the run goes untracked with only a warning.
        """
        cleaned = strip_primus_keys({"mlflow": {"experiment_name": "x"}, "primus_mlflow": {}})
        assert cleaned["mlflow"] == {"experiment_name": "x"}


class TestPrimusSectionParams:
    """Primus-side feature gates must reach MLflow.

    ``_start_run`` logs the config AFTER ``strip_primus_keys`` removed every
    ``primus_*`` section, so on a real FP8 run ``primus_turbo.fp8_linear``
    appeared nowhere and FP8 was indistinguishable from BF16.
    """

    def test_feature_gates_are_logged(self):
        options.load(
            SimpleNamespace(
                primus_turbo={"fp8_linear": True, "fp8_linear_granularity": "tensorwise"},
                primus_mlflow={"enable": True},
            )
        )
        got = mlflow_patches._primus_section_params()
        assert got["primus__primus_turbo.fp8_linear"] == "True"
        assert got["primus__primus_turbo.fp8_linear_granularity"] == "tensorwise"
        assert got["primus__primus_mlflow.enable"] == "True"

    def test_an_fp8_run_is_distinguishable_from_a_bf16_one(self):
        """The property that actually matters: the two must not log the same
        inputs. Before the fix they did."""
        options.load(SimpleNamespace(primus_turbo={"fp8_linear": True}))
        fp8 = mlflow_patches._primus_section_params()
        options.load(SimpleNamespace(primus_turbo={"fp8_linear": False}))
        bf16 = mlflow_patches._primus_section_params()
        assert fp8 != bf16

    def test_unset_values_are_omitted_rather_than_logged_as_none(self):
        options.load(SimpleNamespace(primus_turbo={"fp8_linear": True, "fp8_linear_block_size": None}))
        got = mlflow_patches._primus_section_params()
        assert "primus__primus_turbo.fp8_linear_block_size" not in got

    def test_no_sections_is_empty_not_an_error(self):
        options.load(SimpleNamespace())
        assert mlflow_patches._primus_section_params() == {}


class TestDerivedPrecision:
    """`tags.precision` must answer "what precision ran?" in one click.

    The obvious signals all fail: the filename is never logged, the experiment
    path is a convention (an FP8 run without the override lands in bf16), and
    compute_dtype / torch_dtype / reduce_dtype are identical across a real
    BF16/FP8 pair.
    """

    class _Cfg:
        """Stands in for a recipe: _derive_precision reads ``recipe.cfg``."""

        def __init__(self, dtype="bfloat16"):
            self.cfg = SimpleNamespace(
                get=lambda key, default=None: dtype if key == "model.compute_dtype" else default
            )

    def test_bf16_when_no_low_precision_gate_is_set(self):
        options.load(SimpleNamespace())
        assert mlflow_patches._derive_precision(self._Cfg())["precision"] == "bf16"

    def test_fp8_from_the_resolved_gate_not_the_dtype(self):
        """compute_dtype is still bfloat16 here -- that is the whole point."""
        options.load(
            SimpleNamespace(
                primus_turbo={
                    "fp8_linear": True,
                    "fp8_linear_granularity": "tensorwise",
                    "fp8_linear_format": "hybrid",
                }
            )
        )
        got = mlflow_patches._derive_precision(self._Cfg(dtype="bfloat16"))
        assert got["precision"] == "fp8"
        assert got["precision_detail"] == "fp8/tensorwise/hybrid"

    def test_mx_blockwise_granularity_reports_mxfp8(self):
        options.load(
            SimpleNamespace(primus_turbo={"fp8_linear": True, "fp8_linear_granularity": "mx_blockwise"})
        )
        assert mlflow_patches._derive_precision(self._Cfg())["precision"] == "mxfp8"

    @pytest.mark.parametrize("section", ("primus_turbo", "primus_te"))
    def test_mxfp4_wins_over_fp8_from_either_section(self, section):
        """Both gates on means mxfp4 where they overlap, so it is the headline."""
        options.load(
            SimpleNamespace(
                **(
                    {section: {"mxfp4_linear": True}, "primus_turbo": {"fp8_linear": True}}
                    if section == "primus_te"
                    else {section: {"mxfp4_linear": True, "fp8_linear": True}}
                )
            )
        )
        assert mlflow_patches._derive_precision(self._Cfg())["precision"] == "mxfp4"

    def test_attention_precision_is_reported_separately(self):
        """Linear and attention precision are independently settable gates."""
        options.load(SimpleNamespace(primus_turbo={"fp8_linear": True, "fp8_attention": True}))
        got = mlflow_patches._derive_precision(self._Cfg())
        assert got["precision"] == "fp8"
        assert got["precision_attention"] == "fp8"

    def test_bf16_and_fp8_runs_are_distinguishable(self):
        """The property that matters, stated directly."""
        options.load(SimpleNamespace())
        bf16 = mlflow_patches._derive_precision(self._Cfg())
        options.load(SimpleNamespace(primus_turbo={"fp8_linear": True}))
        fp8 = mlflow_patches._derive_precision(self._Cfg())
        assert bf16["precision"] != fp8["precision"]


class TestRegistration:
    def test_patch_is_registered_for_before_train(self):
        """`after_train` is never dispatched by AutoModelPretrainTrainer, so a
        teardown patch registered there would silently never fire.
        """
        names = [p.id for p in PatchRegistry.iter_patches("automodel", "before_train")]
        assert "automodel.mlflow" in names

    def test_disabled_by_default(self):
        """Disabled must mean the patch body never runs -- no client, no network.

        The gate is the patch condition, so run_patches skips it entirely rather
        than calling a body that returns early.
        """
        options.load(SimpleNamespace())
        ctx = PatchContext(backend="automodel", phase="before_train")
        assert mlflow_patches._enabled(ctx) is False

    def test_enabled_only_by_the_primus_section(self):
        options.load(SimpleNamespace(primus_mlflow=SimpleNamespace(enable=True)))
        ctx = PatchContext(backend="automodel", phase="before_train")
        assert mlflow_patches._enabled(ctx) is True

    def test_every_declared_key_is_recognised(self):
        """A misspelled key reads as unset and turns the feature off silently;
        the trainer's undeclared() warning is what surfaces it."""
        options.load(
            SimpleNamespace(
                primus_mlflow=SimpleNamespace(
                    enable=False,
                    per_step=False,
                    env_allowlist_extra=[],
                    upload_logs=True,
                    upload_traces=False,
                    upload_tracelens_report=False,
                    tracelens_ranks=None,
                    tracelens_output_format="xlsx",
                    upload_max_bytes=2147483648,
                    summary=True,
                )
            )
        )
        assert options.undeclared() == []


class _FakeRecipeModule(SimpleNamespace):
    pass


@pytest.fixture
def fake_recipe_class(monkeypatch):
    """Stand in for nemo_automodel's TrainDiffusionRecipe, which needs a GPU."""

    class TrainDiffusionRecipe:
        calls = []

        def run_train_validation_loop(self):
            TrainDiffusionRecipe.calls.append("ran")
            return "done"

    module = _FakeRecipeModule(TrainDiffusionRecipe=TrainDiffusionRecipe)
    monkeypatch.setitem(sys.modules, "nemo_automodel", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nemo_automodel.recipes", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nemo_automodel.recipes.diffusion", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nemo_automodel.recipes.diffusion.train", module)
    return TrainDiffusionRecipe


class TestInstall:
    def test_install_is_idempotent(self, fake_recipe_class):
        assert mlflow_patches.install() is True
        wrapped_once = fake_recipe_class.run_train_validation_loop
        assert mlflow_patches.install() is True
        assert fake_recipe_class.run_train_validation_loop is wrapped_once

    def test_untracked_when_run_cannot_start(self, fake_recipe_class, monkeypatch):
        """Tracking is observability: a setup failure must not end the run."""
        monkeypatch.setattr(
            mlflow_patches, "_start_run", lambda recipe: (_ for _ in ()).throw(RuntimeError("no server"))
        )
        mlflow_patches.install()
        fake_recipe_class.calls.clear()
        assert fake_recipe_class().run_train_validation_loop() == "done"
        assert fake_recipe_class.calls == ["ran"]

    def test_successful_run_is_finished(self, fake_recipe_class, monkeypatch):
        statuses = []
        monkeypatch.setattr(mlflow_patches, "_start_run", lambda recipe: SimpleNamespace())
        monkeypatch.setattr(mlflow_patches, "_finish_run", statuses.append)
        mlflow_patches.install()
        fake_recipe_class().run_train_validation_loop()
        assert statuses == ["FINISHED"]

    def test_crashed_run_is_failed_not_finished(self, fake_recipe_class, monkeypatch):
        """The point of the whole exercise: evidence that says a crashed run
        succeeded is worse than no evidence. MLflow's atexit handler defaults to
        FINISHED, so the status has to be set explicitly on the way out."""
        statuses = []

        def boom(self):
            raise RuntimeError("OOM")

        fake_recipe_class.run_train_validation_loop = boom
        monkeypatch.setattr(mlflow_patches, "_start_run", lambda recipe: SimpleNamespace())
        monkeypatch.setattr(mlflow_patches, "_finish_run", statuses.append)
        mlflow_patches.install()

        with pytest.raises(RuntimeError, match="OOM"):
            fake_recipe_class().run_train_validation_loop()
        assert statuses == ["FAILED"]

    def test_keyboard_interrupt_is_also_failed(self, fake_recipe_class, monkeypatch):
        """KeyboardInterrupt is a BaseException, so an `except Exception` would
        let a cancelled run be recorded FINISHED by the atexit handler."""
        statuses = []

        def interrupted(self):
            raise KeyboardInterrupt

        fake_recipe_class.run_train_validation_loop = interrupted
        monkeypatch.setattr(mlflow_patches, "_start_run", lambda recipe: SimpleNamespace())
        monkeypatch.setattr(mlflow_patches, "_finish_run", statuses.append)
        mlflow_patches.install()

        with pytest.raises(KeyboardInterrupt):
            fake_recipe_class().run_train_validation_loop()
        assert statuses == ["FAILED"]


class TestRankExtraction:
    """Why this is not a copy of the Megatron rank filter.

    ``torch_profiler`` writes ``rank{rank}.pt.trace.json`` -- no separator before
    the digit. Every Megatron pattern requires one, so a copied filter selects
    nothing and presents as "no traces found".
    """

    def test_automodel_trace_name_resolves(self):
        assert mlflow_patches._extract_rank("rank0.pt.trace.json") == 0
        assert mlflow_patches._extract_rank("rank13.pt.trace.json.gz") == 13

    def test_megatron_trace_names_still_resolve(self):
        assert mlflow_patches._extract_rank("rank_0_step_2.json.gz") == 0
        assert mlflow_patches._extract_rank("rank_7.pt.trace.json") == 7
        assert mlflow_patches._extract_rank("primus-exp-rank[3].json") == 3

    def test_unranked_name_is_none_not_zero(self):
        """None must not collapse to rank 0, or an unranked trace joins every
        rank filter."""
        assert mlflow_patches._extract_rank("profile.pt.trace.json") is None

    def test_filter_keeps_only_requested_ranks(self):
        files = ["/t/rank0.pt.trace.json", "/t/rank1.pt.trace.json", "/t/rank2.pt.trace.json"]
        assert mlflow_patches._filter_by_rank(files, [0, 2]) == [
            "/t/rank0.pt.trace.json",
            "/t/rank2.pt.trace.json",
        ]

    def test_none_means_every_rank_and_empty_means_none(self):
        files = ["/t/rank0.pt.trace.json"]
        assert mlflow_patches._filter_by_rank(files, None) == files
        assert mlflow_patches._filter_by_rank(files, []) == []


class TestRankNormalization:
    def test_string_form_from_yaml_is_parsed(self):
        assert mlflow_patches._normalize_ranks("[0, 2]") == [0, 2]

    def test_unparseable_value_uploads_everything_rather_than_nothing(self):
        """An unreadable filter should over-collect, not silently collect
        nothing: too many traces is recoverable, a missing one is not."""
        assert mlflow_patches._normalize_ranks("not-a-list") is None

    def test_a_list_of_junk_uploads_everything_rather_than_nothing(self):
        """Asked for ranks, parsed none: an unparseable filter, not a request
        for nothing. Returning [] here uploads zero traces -- the exact outcome
        the unparseable-string path already avoids.
        """
        for raw in (["x", "y"], ["-1", "-2"], [None, "abc"], "['x','y']"):
            assert mlflow_patches._normalize_ranks(raw) is None, raw

    def test_an_explicitly_empty_list_still_means_none(self):
        """That one is deliberate, so it is honoured."""
        assert mlflow_patches._normalize_ranks([]) == []

    def test_a_bare_scalar_means_that_one_rank(self):
        """`tracelens_ranks: 0` is the narrowest request anyone can write.

        Reading it as "every rank" would invert it into the widest, and upload
        the gigabytes the config comment exists to warn about.
        """
        assert mlflow_patches._normalize_ranks(0) == [0]
        assert mlflow_patches._normalize_ranks(3) == [3]
        assert mlflow_patches._normalize_ranks("0") == [0]  # YAML scalar via literal_eval
        # Still not a rank spec, and True must not become rank 1.
        assert mlflow_patches._normalize_ranks(True) is None

    def test_junk_entries_dropped_and_result_sorted_unique(self):
        assert mlflow_patches._normalize_ranks([3, "1", -5, True, 3, "x"]) == [1, 3]


class TestSizeCap:
    """Multinode trace sets reach gigabytes and upload from one process."""

    @staticmethod
    def _write(tmp_path, name, size):
        path = tmp_path / name
        path.write_bytes(b"\0" * size)
        return str(path)

    def test_cap_keeps_smallest_first(self, tmp_path):
        small = self._write(tmp_path, "rank0.pt.trace.json", 10)
        medium = self._write(tmp_path, "rank1.pt.trace.json", 100)
        large = self._write(tmp_path, "rank2.pt.trace.json", 10_000)
        kept, dropped = mlflow_patches._cap_total_size([large, small, medium], 200)
        assert kept == sorted([small, medium])
        assert dropped == [large]

    def test_single_oversized_file_is_still_kept(self, tmp_path):
        """A cap smaller than the only file should not yield an empty upload --
        one trace beats none."""
        only = self._write(tmp_path, "rank0.pt.trace.json", 5_000)
        kept, dropped = mlflow_patches._cap_total_size([only], 100)
        assert kept == [only] and dropped == []

    def test_zero_disables_the_cap(self, tmp_path):
        files = [self._write(tmp_path, f"rank{i}.pt.trace.json", 1_000) for i in range(3)]
        kept, dropped = mlflow_patches._cap_total_size(files, 0)
        assert sorted(kept) == sorted(files) and dropped == []

    def test_logs_cap_largest_first_because_rank0_is_the_one_that_matters(self, tmp_path):
        """Smallest-first is right for traces and backwards for logs.

        Rank 0's log is both the biggest and the only one carrying the [TRAIN]
        and [PERF] lines and the patch results, so the trace rule would drop
        precisely the file the upload exists for.
        """
        rank0 = self._write(tmp_path, "rank-0.log", 10_000)  # the useful one
        others = [self._write(tmp_path, f"rank-{i}.log", 100) for i in range(1, 8)]

        kept, _ = mlflow_patches._cap_total_size([rank0] + others, 10_050, smallest_first=False)
        assert rank0 in kept

        # The default ordering, as traces use it, loses exactly that file.
        kept_small, dropped_small = mlflow_patches._cap_total_size([rank0] + others, 10_050)
        assert rank0 in dropped_small and set(others) <= set(kept_small)


class TestLogRotation:
    """Primus file sinks rotate at 10 MB, and loguru rotates by RENAMING.

    The full file becomes ``info.<timestamp>.log`` and a fresh, empty
    ``info.log`` is opened. A name-keyed offset then points past the end of the
    new file, so every seek reads nothing: no perf/* metrics at all, no warning,
    and an empty uploaded log -- on exactly the long runs worth measuring.
    """

    @staticmethod
    def _rotate(path):
        """What loguru does: rename the full file aside, open a fresh one."""
        rotated = str(path).replace("info.log", "info.2026-01-01_00-00-00_000000.log")
        os.rename(path, rotated)
        Path(path).write_bytes(b"")
        return rotated

    def _run_dir(self, tmp_path):
        d = tmp_path / "logs" / "rank-0"
        d.mkdir(parents=True)
        return d

    def test_offset_survives_the_rename(self, tmp_path):
        """The offset must follow the CONTENT, which keeps its inode."""
        d = self._run_dir(tmp_path)
        info = d / "info.log"
        info.write_text("EARLIER RUN\n")
        mlflow_patches._snapshot_log_offsets(str(tmp_path))

        with open(info, "a") as fh:
            fh.write("THIS RUN pre-rotation\n")
        rotated = self._rotate(info)

        # Same inode as the snapshotted file -> the recorded offset still applies.
        assert mlflow_patches._offset_for(rotated, mlflow_patches._log_offsets) == len("EARLIER RUN\n")
        # Fresh file, new inode -> read from the start, not from a stale offset.
        assert mlflow_patches._offset_for(str(info), mlflow_patches._log_offsets) == 0

    def test_a_stale_offset_is_clamped_instead_of_seeking_past_eof(self, tmp_path):
        d = self._run_dir(tmp_path)
        info = d / "info.log"
        info.write_text("x" * 5000)
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        info.write_text("short\n")  # truncated/replaced under us
        assert mlflow_patches._offset_for(str(info), mlflow_patches._log_offsets) == len("short\n")

    def test_the_summary_still_finds_this_run_across_a_rotation(self, tmp_path):
        """End to end: the steps must survive, and the earlier run must not."""
        d = self._run_dir(tmp_path)
        info = d / "info.log"
        info.write_text(TestRunSummary.LINE % (900, 9.0, 1.0, 1.0) + "\n")  # earlier run
        mlflow_patches._snapshot_perf_offsets(str(tmp_path))
        mlflow_patches._snapshot_log_offsets(str(tmp_path))

        with open(info, "a") as fh:
            fh.write("[PERF] model_tflops_per_sample=10.0 tflops_convention=model_flops\n")
            for step in range(5):  # pre-rotation half of this run
                fh.write(TestRunSummary.LINE % (step, 2.0, 4.0, 8.0) + "\n")
        self._rotate(info)
        with open(info, "a") as fh:  # post-rotation half, fresh file
            for step in range(5, 12):
                fh.write(TestRunSummary.LINE % (step, 2.0, 4.0, 8.0) + "\n")

        files = mlflow_patches._find_files(str(tmp_path / "logs"), mlflow_patches._SUMMARY_LOG_PATTERNS)
        assert len(files) == 2  # the sibling is discovered at all
        out = mlflow_patches._summarise_from_logs(
            files, mlflow_patches._log_offsets, mlflow_patches._perf_offsets
        )
        assert out, "a rotated run published no metrics at all"
        assert out["perf/logged_steps"] == 12.0  # this run's 12, not the earlier step 900
        assert out["perf/throughput_tflops_per_gpu"] == pytest.approx(4.0 * 10.0)


@pytest.fixture(autouse=True)
def _no_temp_log_trees_left_behind():
    """Remove any trim temp tree a test created directly.

    _trim_logs_to_this_run mkdtemp's into /tmp and _upload_artifacts is what
    removes it, so a test calling the function on its own leaks one per run.
    Production is unaffected; this keeps the suite from filling /tmp on a shared
    node. Autouse and glob-based so a future test cannot forget.
    """
    import glob as _glob
    import shutil as _shutil

    before = set(_glob.glob("/tmp/primus-mlflow-logs-*"))
    yield
    for path in set(_glob.glob("/tmp/primus-mlflow-logs-*")) - before:
        _shutil.rmtree(path, ignore_errors=True)


class TestUploadedLogsDescribeThisRun:
    """An artifact attached to a run must not be mostly some other run.

    Trimming is by line timestamp, not byte offset. The offsets are taken on
    rank 0 at train-loop entry; every other rank does its logging during
    startup, before that, so an offset-based trim seeks past all of it and
    uploads nothing. Both halves are pinned here.
    """

    LINE = "[%s][root/amd][pre_trainer][ip-localhost][rank-%d/8][INFO]     [--x.py:1] : %s\n"

    def _write(self, logs, rank, name, rows):
        d = logs / f"rank-{rank}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / name, "w") as fh:
            for stamp, msg in rows:
                fh.write(self.LINE % (stamp, rank, msg))
        return d / name

    @staticmethod
    def _stamp(offset_s):
        import datetime

        base = datetime.datetime.fromtimestamp(mlflow_patches._process_start_epoch())
        return (base + datetime.timedelta(seconds=offset_s)).strftime("%Y%m%d %H:%M:%S")

    def test_a_rank_that_only_logged_before_loop_entry_is_not_emptied(self, tmp_path):
        """The bug this replaced an offset-based trim for.

        rank-3 writes everything during startup, so at loop entry its byte
        offset is already EOF and trimming yielded a 0-byte artifact -- the
        rank's whole contribution to the run, gone.
        """
        logs = tmp_path / "logs"
        stale = self._stamp(-86400)  # yesterday's run, same file
        p3 = self._write(
            logs,
            3,
            "info.log",
            [(stale, "LAST RUN setup"), (self._stamp(1), "THIS RUN setup")],
        )
        mlflow_patches._snapshot_log_offsets(str(tmp_path))  # after rank-3 finished

        trimmed, _ = mlflow_patches._trim_logs_to_this_run([str(p3)], str(logs))
        body = Path(trimmed[0]).read_text()
        assert "THIS RUN setup" in body, "this run's lines were dropped"
        assert "LAST RUN setup" not in body, "an earlier run's lines were attributed to this one"

    def test_every_level_is_trimmed_not_just_the_one_the_summary_parses(self, tmp_path):
        logs = tmp_path / "logs"
        stale, fresh = self._stamp(-86400), self._stamp(1)
        for name in ("info.log", "debug.log", "warning.log", "error.log"):
            self._write(logs, 0, name, [(stale, "OLD"), (fresh, "NEW")])
        found = mlflow_patches._find_files(str(logs), ("*.log",))
        assert len(found) == 4
        trimmed, _ = mlflow_patches._trim_logs_to_this_run(found, str(logs))
        for path in trimmed:
            body = Path(path).read_text()
            assert "NEW" in body and "OLD" not in body, path

    def test_an_undatable_file_is_copied_whole_not_dropped(self, tmp_path):
        """Degrade toward over-inclusive. A format this cannot read must not
        silently produce an empty artifact -- that is the failure being fixed."""
        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        odd = logs / "info.log"
        odd.write_text("no timestamps here\nnor here\n")
        trimmed, _ = mlflow_patches._trim_logs_to_this_run([str(odd)], str(tmp_path / "logs"))
        body = Path(trimmed[0]).read_text()
        assert body == "no timestamps here\nnor here\n"

    def test_a_continuation_line_travels_with_its_header(self, tmp_path):
        """A traceback has no timestamp of its own; it belongs to the line that
        dated it, on whichever side of the boundary that fell."""
        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        path = logs / "error.log"
        with open(path, "w") as fh:
            fh.write(self.LINE % (self._stamp(-86400), 0, "OLD failure"))
            fh.write("  File old.py, line 1\n")
            fh.write(self.LINE % (self._stamp(1), 0, "NEW failure"))
            fh.write("  File new.py, line 2\n")
        trimmed, _ = mlflow_patches._trim_logs_to_this_run([str(path)], str(tmp_path / "logs"))
        body = Path(trimmed[0]).read_text()
        assert "NEW failure" in body and "File new.py" in body
        assert "OLD failure" not in body and "File old.py" not in body

    def test_a_late_anchor_cannot_silently_empty_the_upload(self, tmp_path, monkeypatch):
        """The failure the saw_timestamp guard does NOT catch.

        That guard only fires when no timestamp is found. With an anchor that
        lands after the run's own lines, timestamps ARE found and all compare
        older, so every line is dropped and the artifact is empty with nothing
        said. The anchor must therefore be exact, and unavailable must mean
        "upload in full", not "guess".
        """
        logs = tmp_path / "logs"
        path = self._write(logs, 0, "info.log", [(self._stamp(1), "THIS RUN")])

        monkeypatch.setattr(mlflow_patches, "_process_start_epoch", lambda: None)
        files, base = mlflow_patches._trim_logs_to_this_run([str(path)], str(logs))
        assert files == [str(path)] and base == str(logs)  # originals, untrimmed
        body = Path(files[0]).read_text()
        assert "THIS RUN" in body

    def test_the_anchor_is_process_start_not_when_proc_self_was_touched(self):
        """os.path.getctime('/proc/self') is late by an unbounded amount.

        It reports when /proc/<pid> was materialised, which is whenever
        something first looked -- near interpreter start in practice, so the
        common case works and the bug ships. Read field 22 against btime.
        """
        anchor = mlflow_patches._process_start_epoch()
        assert anchor is not None
        with open("/proc/self/stat", "rb") as fh:
            ticks = int(fh.read().rsplit(b")", 1)[1].split()[19])
        with open("/proc/stat", "rb") as fh:
            boot = next(int(line.split()[1]) for line in fh if line.startswith(b"btime"))
        true_start = boot + ticks / os.sysconf("SC_CLK_TCK")
        assert anchor == float(int(true_start))
        assert anchor <= os.path.getctime("/proc/self")  # never later than getctime

    def test_a_nonsense_anchor_is_refused(self, monkeypatch):
        """A future anchor would empty every log, so it must read as absent."""
        monkeypatch.setattr(mlflow_patches, "_time_now", lambda: 0.0)
        assert mlflow_patches._process_start_epoch() is None

    def test_a_leading_continuation_line_is_kept(self, tmp_path):
        """A rotated sibling starts at a byte boundary, so it can begin
        mid-traceback with no timestamp above it. Over-inclusive, not dropped."""
        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        path = logs / "info.2026-01-01_00-00-00_000000.log"
        with open(path, "w") as fh:
            fh.write("    File tail_of_a_traceback.py, line 9\n")
            fh.write(self.LINE % (self._stamp(1), 0, "THIS RUN"))
        trimmed, _ = mlflow_patches._trim_logs_to_this_run([str(path)], str(tmp_path / "logs"))
        body = Path(trimmed[0]).read_text()
        assert "tail_of_a_traceback" in body and "THIS RUN" in body

    def test_the_process_start_anchor_precedes_any_logging_this_run(self):
        """Floored to the second, because the log carries whole seconds: a line
        written a fraction after start would otherwise read as earlier."""
        anchor = mlflow_patches._process_start_epoch()
        assert anchor == int(anchor)
        assert anchor <= time.time()

    def test_the_trimmed_copies_are_cleaned_up_after_upload(self, tmp_path, monkeypatch):
        """The temp tree must not outlive the upload.

        A few MB per run left in /tmp forever is a slow leak on a shared node.
        The originals must survive: log_base is the real logs dir when trimming
        was skipped, and removing that would delete the run's own logs.
        """
        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        info = logs / "info.log"
        info.write_text("EARLIER\n")
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        with open(info, "a") as handle:
            handle.write("THIS RUN\n")

        files, base = mlflow_patches._trim_logs_to_this_run([str(info)], str(tmp_path / "logs"))
        assert base != str(tmp_path / "logs") and os.path.isdir(base)

        monkeypatch.setattr(mlflow_patches.options, "flag", lambda path, default=False: False)
        monkeypatch.setattr(mlflow_patches, "_find_files", lambda root, pats: [str(info)])
        monkeypatch.setattr(mlflow_patches, "_trim_logs_to_this_run", lambda f, d: (list(files), base))
        monkeypatch.setattr(
            mlflow_patches.options, "flag", lambda path, default=False: path.endswith("upload_logs")
        )
        monkeypatch.setattr(mlflow_patches, "_upload_files", lambda *a, **k: 1)
        monkeypatch.setitem(sys.modules, "mlflow", types.ModuleType("mlflow"))

        mlflow_patches._upload_artifacts(str(tmp_path))
        assert not os.path.exists(base)  # temp tree gone
        assert info.exists() and "EARLIER" in info.read_text()  # originals intact

    def test_no_empty_tempdir_when_there_is_nothing_to_trim(self, tmp_path):
        """mkdtemp must not run before there is a file to put in it.

        The downstream cleanup only fires on a real temp tree, so an empty one
        would be left in /tmp once per tracked run.
        """
        import glob as globmod

        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        before = set(globmod.glob("/tmp/primus-mlflow-logs-*"))
        files, base = mlflow_patches._trim_logs_to_this_run([], str(tmp_path / "logs"))
        assert files == [] and base == str(tmp_path / "logs")
        assert set(globmod.glob("/tmp/primus-mlflow-logs-*")) == before

    def test_a_mid_copy_failure_cleans_up_what_it_already_copied(self, tmp_path, monkeypatch):
        """Falling back to the originals must not orphan the partial tree.

        The caller only ever removes a base it was handed, so a base abandoned
        here is never collected.
        """
        import glob as globmod
        import shutil as _shutil

        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        for name in ("info.log", "debug.log"):
            (logs / name).write_text("EARLIER\n")
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        for name in ("info.log", "debug.log"):
            with open(logs / name, "a") as fh:
                fh.write("THIS RUN\n")

        # Both copy branches are patched behind one counter: only info.log has a
        # recorded offset (the snapshot globs info* only), so it takes the
        # seek/copyfileobj path while debug.log takes copyfile.
        calls = {"n": 0}
        real = {"obj": _shutil.copyfileobj, "file": _shutil.copyfile}

        def explode(which):
            def inner(src, dst, *a, **k):
                calls["n"] += 1
                if calls["n"] > 1:  # first file copies, second blows up
                    raise OSError("disk full")
                return real[which](src, dst, *a, **k)

            return inner

        monkeypatch.setattr(_shutil, "copyfileobj", explode("obj"))
        monkeypatch.setattr(_shutil, "copyfile", explode("file"))
        before = set(globmod.glob("/tmp/primus-mlflow-logs-*"))
        files = [str(logs / "info.log"), str(logs / "debug.log")]
        got, base = mlflow_patches._trim_logs_to_this_run(files, str(tmp_path / "logs"))

        assert got == files and base == str(tmp_path / "logs")  # fell back to originals
        assert set(globmod.glob("/tmp/primus-mlflow-logs-*")) == before  # nothing orphaned

    def test_the_cap_measures_the_trimmed_bytes_not_the_originals(self, tmp_path):
        """Trim first, then cap.

        In a reused workspace an earlier run can leave a large log behind. If
        the cap runs on the original size, a small this-run slice gets dropped
        even though the bytes actually uploaded were never near the limit.
        """
        logs = tmp_path / "logs"
        stale, fresh = self._stamp(-86400), self._stamp(1)
        info = self._write(
            logs,
            0,
            "info.log",
            [(stale, "OLD " + "x" * 400)] * 120 + [(fresh, "NEW")],
        )
        assert os.path.getsize(info) > 20_000  # an earlier run's bulk

        trimmed, _ = mlflow_patches._trim_logs_to_this_run([str(info)], str(logs))
        kept, dropped = mlflow_patches._cap_total_size(trimmed, 1000, smallest_first=False)
        assert kept and not dropped  # the this-run slice is nowhere near the cap
        body = Path(kept[0]).read_text()
        assert "NEW" in body and "OLD" not in body

        # Capping the ORIGINAL instead would have dropped it: that is the bug.
        _, dropped_untrimmed = mlflow_patches._cap_total_size([str(info)], 1000)
        assert dropped_untrimmed == []  # single oversized file is still kept
        assert os.path.getsize(info) > 1000 > os.path.getsize(kept[0])

    def test_a_file_with_no_offset_uploads_whole(self, tmp_path):
        """A log that appeared after the snapshot belongs entirely to this run."""
        logs = tmp_path / "logs" / "rank-3"
        logs.mkdir(parents=True)
        seen = logs / "info.log"
        seen.write_text("old\n")
        mlflow_patches._snapshot_log_offsets(str(tmp_path))

        fresh = logs / "warning.log"
        fresh.write_text("all mine\n")
        files, _ = mlflow_patches._trim_logs_to_this_run([str(fresh)], str(tmp_path / "logs"))
        body = Path(files[0]).read_text()
        assert body == "all mine\n"


class TestTraceLensReportsAreFromThisRunOnly:
    """reports_dir is reused, and TraceLens writes into it with exist_ok."""

    def test_a_stale_report_is_not_republished(self, tmp_path, monkeypatch):
        """A run whose TraceLens fails finds the previous run's CSVs in place.

        Collecting them unfiltered would attach another run's analysis to this
        one -- the same misattribution the trace filter exists to prevent, one
        directory along.
        """
        reports = tmp_path / "tracelens_reports" / "rank0"
        reports.mkdir(parents=True)
        stale = reports / "GEMM.csv"
        stale.write_text("op,ms\n")
        os.utime(stale, (1_000_000, 1_000_000))  # long before this run

        mlflow_patches._snapshot_perf_offsets(str(tmp_path))  # sets the anchor
        assert mlflow_patches._written_since_install([str(stale)]) == []

        fresh = reports / "SDPA_fwd.csv"
        fresh.write_text("op,ms\n")
        assert mlflow_patches._written_since_install([str(fresh)]) == [str(fresh)]


class TestTracesAreFromThisRunOnly:
    """exp_root is reused and the profiler overwrites rank{N}.pt.trace.json."""

    @pytest.fixture(autouse=True)
    def _reset(self):
        mlflow_patches._install_wall = 0.0
        yield
        mlflow_patches._install_wall = 0.0

    def test_a_trace_left_by_an_earlier_run_is_not_uploaded_as_this_run_s(self, tmp_path):
        """A run that ends before the profiler's active window completes finds
        the previous run's trace sitting in place and would publish it as its
        own -- evidence attributed to the wrong run, which is worse than none.
        """
        stale = tmp_path / "rank0.pt.trace.json"
        stale.write_text("{}")
        os.utime(stale, (1_000_000, 1_000_000))  # long before this run

        mlflow_patches._snapshot_perf_offsets(str(tmp_path))
        assert mlflow_patches._written_since_install([str(stale)]) == []

        fresh = tmp_path / "rank1.pt.trace.json"
        fresh.write_text("{}")  # written after the snapshot
        assert mlflow_patches._written_since_install([str(fresh)]) == [str(fresh)]

    def test_without_an_anchor_nothing_is_filtered(self, tmp_path):
        """Never silently drop everything: no anchor means no opinion."""
        path = tmp_path / "rank0.pt.trace.json"
        path.write_text("{}")
        os.utime(path, (1_000_000, 1_000_000))
        assert mlflow_patches._written_since_install([str(path)]) == [str(path)]


class TestSummaryIsFinite:
    """One nan must cost its own metric, never the whole summary.

    The same hazard the per-step path guards, on the path that writes the
    headline numbers: MLflow rejects a batch containing a non-finite value, so
    an unfiltered summary loses every perf/* metric to one diverged window.
    """

    LINE = (
        "[TRAIN] step=%d epoch=0 loss=%s avg_loss=0.5 lr=1.0e-04 grad_norm=1.0 "
        "step_time=%ss samples_per_sec=8.00 samples_per_sec_per_gpu=4.00 mem=%sGB"
    )

    def _log(self, tmp_path, diverged_step):
        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        path = logs / "info.log"
        with open(path, "w") as fh:
            for step in range(8):
                if step == diverged_step:
                    fh.write(self.LINE % (step, "nan", "nan", "nan") + "\n")
                else:
                    fh.write(self.LINE % (step, "0.5", "2.000", "8.00") + "\n")
        return path

    def test_a_diverged_window_does_not_take_the_whole_summary_with_it(self, tmp_path):
        path = self._log(tmp_path, diverged_step=6)
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        mlflow_patches._snapshot_perf_offsets(str(tmp_path))
        out = mlflow_patches._summarise_from_logs([str(path)])

        assert out, "the summary was emptied by one bad window"
        assert all(math.isfinite(v) for v in out.values()), out
        # The spoiled mean is omitted; the metrics that survive are still there.
        assert "perf/iteration_time_ms" not in out
        assert out["perf/logged_steps"] == 8.0
        assert out["perf/samples_per_sec_per_gpu"] == pytest.approx(4.0)

    def test_the_warmup_only_path_is_filtered_too(self, tmp_path):
        """Too few windows to average returns early -- past the filter unless
        that path is covered as well."""
        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        path = logs / "info.log"
        path.write_text(self.LINE % (0, "nan", "nan", "nan") + "\n")
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        out = mlflow_patches._summarise_from_logs([str(path)])
        assert all(math.isfinite(v) for v in out.values()), out
        assert out["perf/summary_records"] == 0.0

    def test_a_clean_run_is_untouched(self, tmp_path):
        path = self._log(tmp_path, diverged_step=None)
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        out = mlflow_patches._summarise_from_logs([str(path)])
        assert out["perf/iteration_time_ms"] == pytest.approx(2000.0)


class TestRunSummary:
    """Parsed from the run's own log afterwards, not hooked per step.

    Nothing here may add a GPU sync or a collective to the step; the numbers
    are already in the log, so reading them after the fact costs the run
    nothing.
    """

    LINE = (
        "[TRAIN] step=%d epoch=0 loss=0.5 avg_loss=0.5 lr=1.0e-04 grad_norm=1.0 "
        "step_time=%.3fs samples_per_sec=8.00 samples_per_sec_per_gpu=%.2f mem=%.2fGB"
    )

    def _write(self, tmp_path, rows, name="info.log", extra=""):
        log = tmp_path / name
        log.write_text(
            "\n".join(self.LINE % (i, st, sps, mem) for i, (st, sps, mem) in enumerate(rows)) + extra
        )
        return log

    def test_the_perf_mapping_is_the_shared_one_not_a_local_copy(self, tmp_path):
        """METRIC_SCHEMA owns record-key -> perf/* , so this must not restate it.

        A hand-rolled mapping drifts the moment the schema gains a metric, and
        it has to re-implement the omit-when-None rule that canonical_metrics
        already applies uniformly.
        """
        from primus.tools.metrics.schema import canonical_metrics

        log = self._write(tmp_path, [(2.0, 4.0, 8.0)] * (WARMUP_SKIP + 3))
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        out = mlflow_patches._summarise_from_logs([str(log)])

        records, _ = parse_log_file(str(log))
        stats = compute_averages(records)
        for key, value in canonical_metrics("automodel", stats).items():
            assert out[key] == pytest.approx(value), key

    def test_the_warmup_window_is_the_shared_one(self, tmp_path):
        """``WARMUP_SKIP`` records are dropped, not one.

        The count is not this file's to choose: it belongs to
        ``automodel_log``, so that a summary here and a benchmark table built
        from the same log agree about the same run.
        """
        rows = [(9.0, 0.50, 5.0)] + [(2.0, 4.00, 30.0)] * WARMUP_SKIP
        out = mlflow_patches._summarise_from_logs([str(self._write(tmp_path, rows))])

        assert out["perf/logged_steps"] == float(len(rows))  # everything the run logged
        assert out["perf/summary_records"] == float(len(rows) - WARMUP_SKIP)
        assert out["perf/iteration_time_ms"] == 2000.0  # the warmup 9.0s is not in it
        assert out["perf/samples_per_sec_per_gpu"] == 4.00
        assert out["perf/max_memory_allocated_gb"] == 30.0  # not the 5.0 warmup

    def test_throughput_is_a_harmonic_mean_not_a_median(self, tmp_path):
        """A rate's correct aggregate. The two differ, so this pins which one.

        Rates 1, 2 and 4 over three post-warmup windows: median 2.0, harmonic
        mean 12/7 = 1.714...
        """
        rows = [(1.0, 9.99, 1.0)] * WARMUP_SKIP + [(1.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 4.0, 1.0)]
        out = mlflow_patches._summarise_from_logs([str(self._write(tmp_path, rows))])
        assert out["perf/samples_per_sec_per_gpu"] == pytest.approx(12.0 / 7.0)

    def test_the_excluded_warmup_is_reported_not_discarded(self, tmp_path):
        """A compile step that suddenly doubles is worth seeing."""
        rows = [(9.0, 1.0, 5.0)] + [(2.0, 1.0, 30.0)] * WARMUP_SKIP
        out = mlflow_patches._summarise_from_logs([str(self._write(tmp_path, rows))])
        assert out["perf/warmup_iteration_time_ms"] == 9000.0
        assert out["perf/warmup_memory_allocated_gb"] == 5.0

    def test_a_run_shorter_than_the_warmup_window_says_so(self, tmp_path):
        """No steady state to average. The warmup record is still reported, and
        ``summary_records == 0`` says which case you are in -- rather than a
        throughput figure built on warmup."""
        out = mlflow_patches._summarise_from_logs([str(self._write(tmp_path, [(7.0, 1.5, 12.0)]))])
        assert out["perf/logged_steps"] == 1.0
        assert out["perf/summary_records"] == 0.0
        assert out["perf/warmup_iteration_time_ms"] == 7000.0
        assert "perf/iteration_time_ms" not in out
        assert "perf/samples_per_sec_per_gpu" not in out

    def test_no_tflops_without_a_perf_line(self, tmp_path):
        """TFLOP/s is read from the trainer's ``[PERF]`` line, never invented.

        A run with ``primus_perf.emit_model_tflops`` off, or an architecture
        with no FLOPs formula, reports none rather than a wrong one.
        """
        rows = [(1.0, 1.0, 1.0)] * (WARMUP_SKIP + 1)
        out = mlflow_patches._summarise_from_logs([str(self._write(tmp_path, rows))])
        assert not any("tflop" in key.lower() for key in out)

    def test_tflops_comes_from_the_perf_line(self, tmp_path):
        """TFLOP/s per GPU is the per-sample count times samples/s per GPU."""
        rows = [(1.0, 9.99, 1.0)] * WARMUP_SKIP + [(1.0, 4.0, 1.0)] * 2
        log = self._write(
            tmp_path, rows, extra="\n[PERF] model_tflops_per_sample=32.25 tflops_convention=model_flops\n"
        )
        out = mlflow_patches._summarise_from_logs([str(log)])
        assert out["perf/throughput_tflops_per_gpu"] == pytest.approx(4.0 * 32.25)

    def test_the_perf_line_is_read_from_before_the_loop_entry_offset(self, tmp_path):
        """The [PERF] line precedes every [TRAIN] line, and the two offsets differ.

        The trainer emits [PERF] from ``train()``, BEFORE it calls
        ``run_train_validation_loop``, so the loop-entry offset is already past
        it and the summary silently loses its TFLOP/s. The install-time offset
        is earlier and does see it.
        """
        log = tmp_path / "info.log"
        preamble = "[PERF] model_tflops_per_sample=32.25 tflops_convention=model_flops\n"
        log.write_text(preamble)
        perf_offsets = offsets_for(log, 0)  # install time: before the [PERF] line
        loop_offset = log.stat().st_size  # loop entry: after it
        with open(log, "a") as handle:
            for i in range(WARMUP_SKIP + 2):
                handle.write(self.LINE % (i, 1.0, 4.0, 1.0) + "\n")

        out = mlflow_patches._summarise_from_logs([str(log)], offsets_for(log, loop_offset), perf_offsets)
        assert out["perf/samples_per_sec_per_gpu"] == pytest.approx(4.0)
        assert out["perf/throughput_tflops_per_gpu"] == pytest.approx(4.0 * 32.25)

    def test_no_tflops_inherited_from_an_earlier_run(self, tmp_path):
        """A run with emit_model_tflops off reports none, not the last run's.

        The install-time offset is what makes this hold: a [PERF] line written
        before this run's patch was installed belongs to an earlier run.
        """
        log = tmp_path / "info.log"
        log.write_text("[PERF] model_tflops_per_sample=99.9 tflops_convention=model_flops\n")
        perf_offsets = offsets_for(log, log.stat().st_size)  # installed after that line
        with open(log, "a") as handle:
            for i in range(WARMUP_SKIP + 2):
                handle.write(self.LINE % (i, 1.0, 4.0, 1.0) + "\n")

        out = mlflow_patches._summarise_from_logs([str(log)], offsets_for(log, 0), perf_offsets)
        assert "perf/throughput_tflops_per_gpu" not in out

    def test_log_without_train_lines_yields_nothing(self, tmp_path):
        log = tmp_path / "train.log"
        log.write_text("INFO something unrelated\n")
        assert mlflow_patches._summarise_from_logs([str(log)]) == {}

    def test_missing_file_does_not_raise(self):
        assert mlflow_patches._summarise_from_logs(["/nonexistent/train.log"]) == {}


class TestSummaryCountsThisRunOnly:
    """Guards for a run that reported 16 steps for a 4-step job.

    Two faults combined: the summary globbed ``*.log`` and info/debug hold
    byte-identical ``[TRAIN]`` lines, so every step counted twice; and logs are
    appended across runs in one workspace, so an earlier run's steps were still
    there -- peak memory was already a max across two runs. Nothing caught it
    because nothing compared records found against steps requested, which is
    the first test here.
    """

    LINE = TestRunSummary.LINE

    @pytest.fixture(autouse=True)
    def _reset_offsets(self):
        """``_log_offsets`` is module state; a leaked value would silently make
        a later test pass for the wrong reason."""
        mlflow_patches._log_offsets = {}
        yield
        mlflow_patches._log_offsets = {}

    def _rank_log(self, tmp_path, rank=0, name="info.log"):
        directory = tmp_path / "logs" / "pre_trainer" / f"rank-{rank}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / name

    def _append_run(self, path, steps, step_time=4.3, sps=3.70, mem=36.93):
        """Append one run's worth of [TRAIN] lines, as the recipe would."""
        with open(path, "a", encoding="utf-8") as handle:
            for i in range(steps):
                handle.write(self.LINE % (i, step_time, sps, mem) + "\n")

    def _summarise(self, tmp_path):
        """Drive the exact path ``_upload_artifacts`` uses: same glob patterns,
        same offsets. A test that called ``_summarise_from_logs`` with a
        hand-picked file list would not have caught the original bug, because
        the bug was in which files got picked."""
        files = mlflow_patches._find_files(str(tmp_path / "logs"), mlflow_patches._SUMMARY_LOG_PATTERNS)
        return mlflow_patches._summarise_from_logs(files, mlflow_patches._log_offsets)

    @pytest.mark.parametrize("requested_steps", [1, 4, 20])
    def test_every_record_the_run_emitted_is_counted_exactly_once(self, tmp_path, requested_steps):
        """The run emitted N [TRAIN] records; the summary must report N.

        Records, not steps: ``perf/logged_steps`` counts log *windows*, which
        differ from steps whenever ``log_remote_every_steps`` exceeds 1. That
        relationship is pinned below; this pins only that nothing is
        double-counted or dropped.
        """
        log = self._rank_log(tmp_path)
        log.touch()
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        self._append_run(log, requested_steps)

        assert self._summarise(tmp_path)["perf/logged_steps"] == float(requested_steps)

    @pytest.mark.parametrize(
        "max_steps, log_every, expected_records",
        [
            (4, 1, 4),  # wan_synthetic_pre_trainer
            (4, 2, 2),  # flux_synth_pre_trainer -- observed on a real run
            (20, 2, 10),
            (20, 5, 4),
        ],
    )
    def test_record_count_follows_the_logging_interval(
        self, tmp_path, max_steps, log_every, expected_records
    ):
        """Guards against reading perf/logged_steps as a step count.

        Anyone comparing it against max_steps on a Flux run sees half the number
        and reasonably concludes records are being dropped -- the same shape as
        the bug this class exists for, with an innocent cause.
        """
        log = self._rank_log(tmp_path)
        log.touch()
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        with open(log, "a", encoding="utf-8") as handle:
            for step in range(0, max_steps, log_every):
                handle.write(self.LINE % (step, 4.3, 3.70, 36.93) + "\n")

        assert self._summarise(tmp_path)["perf/logged_steps"] == float(expected_records)

    def test_requested_steps_still_match_after_earlier_runs_dirtied_the_log(self, tmp_path):
        """The real failure: two previous runs left 8 lines in info.log, and a
        third 4-step run reported 16."""
        log = self._rank_log(tmp_path)
        self._append_run(log, 4)  # run 1
        self._append_run(log, 4)  # run 2

        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        self._append_run(log, 4)  # run 3 -- the one being summarised

        assert self._summarise(tmp_path)["perf/logged_steps"] == 4.0

    def test_summary_reads_one_file_per_rank_not_every_log_level(self, tmp_path):
        """info.log and debug.log carry the same [TRAIN] lines on a real run."""
        for name in ("info.log", "debug.log", "error.log", "warning.log"):
            self._rank_log(tmp_path, name=name).touch()

        selected = mlflow_patches._find_files(str(tmp_path / "logs"), mlflow_patches._SUMMARY_LOG_PATTERNS)

        assert [os.path.basename(p) for p in selected] == ["info.log"]

    def test_identical_debug_log_does_not_double_the_count(self, tmp_path):
        info = self._rank_log(tmp_path, name="info.log")
        debug = self._rank_log(tmp_path, name="debug.log")
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        self._append_run(info, 4)
        debug.write_text(info.read_text(), encoding="utf-8")  # byte-identical

        assert self._summarise(tmp_path)["perf/logged_steps"] == 4.0

    def test_peak_memory_is_this_runs_not_a_cross_run_max(self, tmp_path):
        """The metric that was genuinely wrong, rather than wrong-but-masked."""
        log = self._rank_log(tmp_path)
        self._append_run(log, WARMUP_SKIP + 2, mem=99.0)  # an earlier, larger-footprint run
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        self._append_run(log, WARMUP_SKIP + 2, mem=36.93)

        assert self._summarise(tmp_path)["perf/max_memory_allocated_gb"] == 36.93

    def test_an_earlier_runs_step_times_are_not_averaged_in(self, tmp_path):
        """The aggregate is robust to a few outliers, which is why this hid for
        so long. Make the earlier run big enough that it cannot hide."""
        log = self._rank_log(tmp_path)
        self._append_run(log, 10, step_time=100.0)
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        self._append_run(log, WARMUP_SKIP + 2, step_time=4.3)

        out = self._summarise(tmp_path)
        assert out["perf/iteration_time_ms"] == 4300.0
        assert out["perf/logged_steps"] == float(WARMUP_SKIP + 2)

    def test_log_created_after_the_snapshot_is_read_in_full(self, tmp_path):
        """A rank whose log does not exist yet at snapshot time has no offset;
        all of its content belongs to this run."""
        existing = self._rank_log(tmp_path, rank=0)
        self._append_run(existing, 4)
        mlflow_patches._snapshot_log_offsets(str(tmp_path))

        self._append_run(existing, 4)
        self._append_run(self._rank_log(tmp_path, rank=1), 4)  # appeared later

        assert self._summarise(tmp_path)["perf/logged_steps"] == 8.0

    def test_artifact_upload_still_collects_every_log_level(self, tmp_path):
        """Narrowing the summary must not narrow the upload: an error.log is
        exactly what someone debugging a failed run wants attached."""
        for name in ("info.log", "debug.log", "error.log", "warning.log"):
            self._rank_log(tmp_path, name=name).touch()

        uploaded = mlflow_patches._find_files(str(tmp_path / "logs"), ("*.log",))

        assert sorted(os.path.basename(p) for p in uploaded) == [
            "debug.log",
            "error.log",
            "info.log",
            "warning.log",
        ]

    def test_absent_offset_entry_reads_whole_file(self, tmp_path):
        """Guards the default branch directly: no offsets at all means no
        filtering, which is what keeps the existing callers correct."""
        log = self._rank_log(tmp_path)
        self._append_run(log, 3)

        assert mlflow_patches._summarise_from_logs([str(log)])["perf/logged_steps"] == 3.0


class TestPerStepMetrics:
    """Last rank only, host-side values, batched per log window, async.

    The cost guarded against is blocking I/O, not a GPU sync: the recipe
    already calls .item() every window for its own [TRAIN] line. What per-step
    logging adds is an HTTPS POST to another region, which must never happen on
    the training thread.
    """

    LINE = TestRunSummary.LINE

    @pytest.fixture(autouse=True)
    def _reset(self):
        # Every global these tests dirty, and only globals that exist: setattr on
        # a name the module does not define creates it silently, so a fixture
        # naming the wrong one resets nothing and still looks like it works.
        names = (
            "_per_step_queue",
            "_per_step_thread",
            "_train_line_handler",
            "_heartbeat_thread",
            "_heartbeat_stop",
            "_previous_step_seen",
            "_previous_step_wall",
        )
        for name in names:
            assert hasattr(mlflow_patches, name), name
        clean = {
            "_per_step_queue": None,
            "_per_step_thread": None,
            "_train_line_handler": None,
            "_heartbeat_thread": None,
            "_heartbeat_stop": None,
            "_previous_step_seen": -1,
            "_previous_step_wall": 0.0,
        }
        for name, value in clean.items():
            setattr(mlflow_patches, name, value)
        yield
        for name, value in clean.items():
            setattr(mlflow_patches, name, value)

    def test_per_step_off_still_arms_liveness_but_logs_no_step_metrics(self):
        """per_step off is not "nothing": the heartbeat still needs a way out.

        What per_step decides is whether every log window becomes a network
        call. Liveness is cheaper than that and is wanted anyway, so the queue
        and flusher are armed for the heartbeat to ride.
        """
        options.load(SimpleNamespace(primus_mlflow={"per_step": False, "heartbeat_seconds": 60}))
        mlflow_patches._start_per_step("run-abc")
        assert mlflow_patches._per_step_queue is not None  # heartbeat transport

        self._feed(self.LINE % (8, 1.5, 2.56, 47.54), per_step=False)
        assert mlflow_patches._per_step_queue.empty()  # but no per-step metrics
        assert mlflow_patches._previous_step_seen == 8  # progress still tracked
        mlflow_patches._stop_per_step()

    def test_both_off_arms_nothing_at_all(self):
        """With no consumer there must be no producer either.

        per_step off and heartbeat 0 means nothing drains the queue, so arming
        one buys nothing and costs the log handler's test on every record in
        the process -- during torch.compile, thousands per run.
        """
        options.load(SimpleNamespace(primus_mlflow={"per_step": False, "heartbeat_seconds": 0}))
        mlflow_patches._start_per_step("run-abc")
        assert mlflow_patches._per_step_queue is None
        assert mlflow_patches._per_step_thread is None
        assert mlflow_patches._train_line_handler is None

    def test_step_progress_does_not_carry_over_between_runs(self):
        """Two runs in one process must not share a previous-step timestamp.

        Otherwise the second run's first heartbeat reports
        seconds_since_previous_step measured from the FIRST run's last step --
        a wedge that never happened.
        """
        options.load(SimpleNamespace(primus_mlflow={"per_step": False, "heartbeat_seconds": 60}))
        mlflow_patches._start_per_step("run-one")
        self._feed(self.LINE % (99, 1.5, 2.56, 47.54), per_step=False)
        assert mlflow_patches._previous_step_seen == 99
        mlflow_patches._stop_per_step()

        mlflow_patches._start_per_step("run-two")
        assert mlflow_patches._previous_step_seen == -1
        assert mlflow_patches._previous_step_wall == 0.0
        mlflow_patches._stop_per_step()

    def test_heartbeat_can_be_switched_off(self):
        options.load(SimpleNamespace(primus_mlflow={"per_step": False, "heartbeat_seconds": 0}))
        mlflow_patches._start_heartbeat()
        assert mlflow_patches._heartbeat_thread is None

    def test_heartbeat_is_armed_even_when_per_step_is_on(self, monkeypatch):
        """The per-step stream is not a substitute for the heartbeat.

        A stream that stopped looks the same whether the process was killed or
        is alive and wedged on a collective. Only the timer separates them, so
        arming it is not conditional on per_step. ``heartbeat_seconds: 0``
        remains the off switch.
        """
        armed = []
        monkeypatch.setattr(mlflow_patches, "_start_heartbeat", lambda: armed.append(True))
        options.load(SimpleNamespace(primus_mlflow={"per_step": True}))
        mlflow_patches._start_per_step("run-abc")
        assert armed == [True]
        mlflow_patches._stop_per_step()

    def _drive_heartbeat_once(self, started):
        """Run exactly one heartbeat iteration, with no thread and no sleeping."""

        class _OneShot:
            def __init__(self):
                self.calls = 0

            def wait(self, _interval):
                self.calls += 1
                return self.calls > 1  # False once -> body runs once, then stop

        mlflow_patches._heartbeat_loop(_OneShot(), 0, started)

    def test_heartbeat_reports_seconds_since_previous_step(self):
        """One number that reads correctly on MLflow's default step axis.

        Every heartbeat is logged at the last observed step, so on a wedged run
        they share an x-coordinate and collapse to a single point against step.
        This series carries the same signal without needing the time axis.
        """
        import queue as _queue
        import time as _time

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=16)
        mlflow_patches._previous_step_seen = 7
        mlflow_patches._previous_step_wall = _time.time() - 30.0

        self._drive_heartbeat_once(started=_time.time())

        metrics, step = mlflow_patches._per_step_queue.get_nowait()
        assert step == 7
        assert metrics["primus/previous_step"] == 7.0
        assert 29.0 < metrics["primus/seconds_since_previous_step"] < 31.0

    def test_heartbeat_before_the_first_step_measures_from_run_start(self):
        """Warmup and compile happen before any [TRAIN] line exists.

        Measuring from an unset ``_previous_step_wall`` would report the Unix
        epoch as the previous step, which is worse than useless on a chart. It
        falls back to when the heartbeat armed.
        """
        import queue as _queue
        import time as _time

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=16)
        mlflow_patches._previous_step_seen = -1
        mlflow_patches._previous_step_wall = 0.0

        self._drive_heartbeat_once(started=_time.time() - 5.0)

        metrics, step = mlflow_patches._per_step_queue.get_nowait()
        assert step == 0  # negative step would be rejected by MLflow
        assert 4.0 < metrics["primus/seconds_since_previous_step"] < 6.0

    def _feed(self, line, per_step=True):
        """Push one log record through the live monitor, as logging would."""
        import logging as _logging

        options.load(SimpleNamespace(primus_mlflow={"per_step": per_step}))

        record = _logging.LogRecord("x", _logging.INFO, __file__, 0, line, None, None)
        mlflow_patches._TrainLineHandler().emit(record)

    def test_a_diverged_run_still_publishes_its_finite_fields(self):
        """nan in ANY field must cost that field, never the whole batch.

        The log pattern admits nan/inf for lr and step_time as well as loss and
        grad_norm, and MLflow rejects a batch containing one -- so a filter that
        covers only the loss fields loses every metric from exactly the diverged
        run someone needs to look at.
        """
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed(
            "[TRAIN] step=11 epoch=0 loss=nan avg_loss=nan lr=nan grad_norm=inf "
            "step_time=nans samples_per_sec=8.00 samples_per_sec_per_gpu=3.25 mem=12.50GB"
        )
        metrics, step = mlflow_patches._per_step_queue.get_nowait()
        assert step == 11
        # Every non-finite field dropped, including lr and the step time...
        assert "train/lr" not in metrics
        assert "train/iteration_time_ms" not in metrics
        assert "train/loss" not in metrics
        assert "train/grad_norm" not in metrics
        # ...and the finite ones survive.
        assert metrics["train/samples_per_sec_per_gpu"] == 3.25
        assert metrics["train/max_memory_allocated_gb"] == 12.5
        assert all(math.isfinite(v) for v in metrics.values())

    def test_an_all_nan_line_enqueues_nothing(self):
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed(
            "[TRAIN] step=12 epoch=0 loss=nan avg_loss=nan lr=nan grad_norm=nan "
            "step_time=nans samples_per_sec=nan samples_per_sec_per_gpu=nan mem=nanGB"
        )
        assert mlflow_patches._per_step_queue.empty()

    def test_live_line_yields_both_loss_and_perf_series(self):
        """The reason this replaced the two monkey-patches.

        Those could reach throughput and memory only; loss lives in a local
        dict the recipe never exposes, and loss is the series someone watching
        a long run actually wants.
        """
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed(self.LINE % (6, 1.5, 2.56, 47.54))

        metrics, step = mlflow_patches._per_step_queue.get_nowait()
        assert step == 6  # taken from the line, not a counter
        assert metrics["train/iteration_time_ms"] == 1500.0  # seconds -> ms
        assert metrics["train/samples_per_sec_per_gpu"] == 2.56
        assert metrics["train/max_memory_allocated_gb"] == 47.54
        assert metrics["train/loss"] == 0.5
        assert metrics["train/avg_loss"] == 0.5

    def test_step_is_the_recipes_own_step_number(self):
        """Not a count of records: at log_remote_every_steps=2 the recipe emits
        steps 1, 3, 5... and the x-axis must say so."""
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        for s in (1, 3, 5):
            self._feed(self.LINE % (s, 1.5, 2.56, 47.54))
        assert [mlflow_patches._per_step_queue.get_nowait()[1] for _ in range(3)] == [1, 3, 5]

    def test_non_train_lines_are_ignored(self):
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed("[INFO] Epoch 1 complete. avg_loss=1.234")
        self._feed("something with loss= in it but no marker")
        assert mlflow_patches._per_step_queue.empty()

    def test_a_malformed_train_line_never_raises(self):
        """A handler that raises breaks logging itself, taking the run's own
        output with it. Telemetry is never worth that."""
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed("[TRAIN] step=nan loss=??? mem=GB")  # must not raise
        assert mlflow_patches._per_step_queue.empty()

    def test_no_tflops_invented_per_step_either(self):
        """The recipe logs no FLOPs; the live path must not imply otherwise."""
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed(self.LINE % (2, 1.0, 1.0, 1.0))
        metrics, _ = mlflow_patches._per_step_queue.get_nowait()
        assert not any("tflop" in k.lower() for k in metrics)

    def test_summary_and_live_monitor_share_one_parser(self):
        """They must agree about what the run did.

        Both go through ``primus.tools.metrics.automodel_log``, so this pins that
        neither grew a second pattern. Every record here carries the same values,
        so the live value and the summary's aggregate are equal by construction
        and any divergence is a parsing difference, not an arithmetic one.
        """
        import os as _os
        import queue as _queue
        import tempfile

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed(self.LINE % (4, 2.0, 3.25, 12.5))
        live, _ = mlflow_patches._per_step_queue.get_nowait()

        path = _os.path.join(tempfile.mkdtemp(), "info.log")
        with open(path, "w") as handle:
            for step in range(WARMUP_SKIP + 2):
                handle.write(self.LINE % (step, 2.0, 3.25, 12.5) + "\n")
        summary = mlflow_patches._summarise_from_logs([path])

        assert live["train/iteration_time_ms"] == summary["perf/iteration_time_ms"]
        assert live["train/samples_per_sec_per_gpu"] == summary["perf/samples_per_sec_per_gpu"]

    def test_series_names_are_derived_from_the_summary_names(self):
        """One definition, so the two namespaces cannot drift apart.

        The series keys used here must BE series_name() of their summary
        counterparts, not a second spelling that happens to match today.
        """
        from primus.tools.metrics import schema

        assert mlflow_patches._STEP_ITERATION_TIME_MS == schema.series_name(schema.PERF_ITERATION_TIME_MS)
        assert mlflow_patches._STEP_SAMPLES_PER_SEC_PER_GPU == schema.series_name(
            schema.PERF_SAMPLES_PER_SEC_PER_GPU
        )
        assert mlflow_patches._STEP_MAX_MEMORY_ALLOCATED_GB == schema.series_name(
            schema.PERF_MAX_MEMORY_ALLOCATED_GB
        )

    def test_the_series_and_the_summary_do_not_share_a_key(self):
        """Two namespaces, one meaning each.

        Sharing a key makes the two indistinguishable at read time -- every point
        carries step 0, so a client asking for one "latest" value could get a step
        instead of the run's summary.
        """
        import os as _os
        import queue as _queue
        import tempfile

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=8)
        self._feed(self.LINE % (4, 2.0, 3.25, 12.5))
        live, _ = mlflow_patches._per_step_queue.get_nowait()

        path = _os.path.join(tempfile.mkdtemp(), "info.log")
        with open(path, "w") as handle:
            for step in range(WARMUP_SKIP + 2):
                handle.write(self.LINE % (step, 2.0, 3.25, 12.5) + "\n")
        summary = mlflow_patches._summarise_from_logs([path])

        assert not (set(live) & set(summary)), sorted(set(live) & set(summary))
        assert all(k.startswith("train/") for k in live), sorted(live)
        assert all(k.startswith("perf/") for k in summary), sorted(summary)

    def test_enqueue_is_a_noop_when_disarmed(self):
        """A capture hook left installed after teardown must not raise."""
        mlflow_patches._per_step_queue = None
        mlflow_patches._enqueue_per_step({"perf/x": 1.0}, 1)  # must not raise

    def test_queue_is_bounded_and_drops_rather_than_blocks(self):
        """A stalled tracking server must never apply backpressure to training.

        Blocking here would be the exact failure the design forbids, arriving
        by a different route than a GPU sync.
        """
        import queue as _queue

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=1)
        mlflow_patches._enqueue_per_step({"perf/a": 1.0}, 1)
        mlflow_patches._enqueue_per_step({"perf/b": 2.0}, 2)  # full: dropped, not blocked
        assert mlflow_patches._per_step_queue.qsize() == 1

    def test_stop_without_start_is_safe(self):
        mlflow_patches._stop_per_step()  # must not raise

    def test_a_full_queue_still_receives_the_stop_sentinel(self):
        """The sentinel blocks where the metric path drops.

        A full queue IS the stalled-server case teardown exists for. put_nowait
        would raise Full exactly there, abandoning the flusher with a queue's
        worth of points unsent -- so the sentinel waits for room.
        """
        import queue as _queue
        import threading

        mlflow_patches._per_step_queue = _queue.Queue(maxsize=2)
        mlflow_patches._per_step_queue.put_nowait(({"train/loss": 1.0}, 1))
        mlflow_patches._per_step_queue.put_nowait(({"train/loss": 2.0}, 2))
        assert mlflow_patches._per_step_queue.full()

        drained = []

        def slow_consumer():
            while True:
                item = mlflow_patches._per_step_queue.get()
                if item is mlflow_patches._PER_STEP_STOP:
                    drained.append("STOP")
                    return
                drained.append(item)

        worker = threading.Thread(target=slow_consumer, daemon=True)
        mlflow_patches._per_step_thread = worker
        worker.start()
        mlflow_patches._stop_per_step(timeout=5.0)

        assert drained[-1] == "STOP"  # sentinel arrived despite the full queue
        assert len(drained) == 3  # and the queued points were not discarded
        assert mlflow_patches._per_step_queue is None
        assert mlflow_patches._per_step_thread is None

    def test_a_setup_failure_does_not_leave_the_flusher_running(self, monkeypatch):
        """Clearing the queue but not the thread strands a live flusher.

        _stop_per_step returns early on a None queue, so it would never be
        signalled and never joined.
        """
        # Spawns the flusher, which imports mlflow.entities off the main thread.
        # Without mlflow that raises inside the thread, which pytest reports as a
        # warning rather than a failure -- so this would pass under a bare
        # environment and fail under -W error.
        pytest.importorskip("mlflow")

        options.load(SimpleNamespace(primus_mlflow={"per_step": True, "heartbeat_seconds": 0}))
        monkeypatch.setattr(
            mlflow_patches,
            "_install_train_line_handler",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        mlflow_patches._start_per_step("run-abc")
        assert mlflow_patches._per_step_queue is None
        assert mlflow_patches._per_step_thread is None

    def test_worker_logs_against_an_explicit_run_id(self, monkeypatch):
        """Regression: the fluent API cannot be used from the flusher thread.

        mlflow._active_run_stack is a ThreadLocalVariable, so a worker thread sees
        active_run() is None and mlflow.log_metrics drops everything silently --
        run FINISHED, summary attached, per-step series absent. The worker must
        carry the run id and use MlflowClient.
        """
        import queue as _queue
        import threading

        # The one test in this file that needs MLflow present, so it skips rather
        # than erroring -- everything else here holds the file's promise of no
        # torch, no MLflow, no AutoModel.
        pytest.importorskip("mlflow")

        # Import on the main thread first. Importing mlflow.tracking inside the
        # worker races its own package initialisation and raises a circular
        # ImportError -- an artefact of the test, not the code under test.
        import mlflow.artifacts  # noqa: F401
        import mlflow.tracking

        calls = []

        class FakeClient:
            def log_batch(self, run_id, metrics=None, **kw):
                calls.append(
                    (run_id, {m.key: m.value for m in (metrics or [])}, [m.step for m in (metrics or [])])
                )

        monkeypatch.setattr(mlflow.tracking, "MlflowClient", FakeClient)

        q = _queue.Queue()
        q.put(({"perf/iteration_time_ms": 1500.0}, 4))
        q.put(mlflow_patches._PER_STEP_STOP)
        t = threading.Thread(target=mlflow_patches._per_step_worker, args=(q, "run-abc"), daemon=True)
        t.start()
        t.join(timeout=5)

        assert not t.is_alive()
        assert calls, "worker logged nothing -- the thread-local trap is back"
        run_id, metrics, steps = calls[0]
        assert run_id == "run-abc"
        assert metrics == {"perf/iteration_time_ms": 1500.0}
        assert steps == [4]

    def test_per_step_without_a_run_id_is_declined(self):
        """Arming capture with nowhere to send it is pure cost."""
        options.load(SimpleNamespace(primus_mlflow={"per_step": True}))
        mlflow_patches._start_per_step(None)
        assert mlflow_patches._per_step_queue is None

    def test_a_flusher_that_cannot_reach_the_server_drains_instead_of_dying(self, monkeypatch):
        """A bad tracking URI raises at client construction, above the loop.

        Unguarded, the thread dies before consuming anything: no
        [PrimusMLflow] warning, the queue fills, and teardown then blocks the
        full sentinel timeout waiting for a drainer that was never alive.
        """
        import queue as _queue
        import threading

        pytest.importorskip("mlflow")
        import mlflow.tracking

        def explode():
            raise RuntimeError("unreachable tracking server")

        monkeypatch.setattr(mlflow.tracking, "MlflowClient", explode)

        q = _queue.Queue()
        for step in range(3):
            q.put(({"train/loss": 1.0}, step))
        q.put(mlflow_patches._PER_STEP_STOP)

        t = threading.Thread(target=mlflow_patches._per_step_worker, args=(q, "run-x"), daemon=True)
        t.start()
        t.join(timeout=5)
        assert not t.is_alive(), "the flusher died instead of draining"
        assert q.empty(), "the queue would have filled and stalled teardown"

    def test_worker_drains_and_exits_on_sentinel(self):
        """Teardown must not hang on a server that stopped answering."""
        import queue as _queue
        import threading

        pytest.importorskip("mlflow")  # the worker imports mlflow.entities

        q = _queue.Queue()
        q.put(_queue.Empty)  # junk item: the worker must survive it
        q.put(mlflow_patches._PER_STEP_STOP)
        t = threading.Thread(target=mlflow_patches._per_step_worker, args=(q, "run-xyz"), daemon=True)
        t.start()
        t.join(timeout=5)
        assert not t.is_alive()


class TestArtifactUploadIsNonFatal:
    def test_upload_failure_does_not_change_the_run_status(self, monkeypatch):
        """A tracking server having a bad day must not turn a finished training
        run into a failed one."""
        statuses = []
        monkeypatch.setattr(
            mlflow_patches,
            "_upload_artifacts",
            lambda root: (_ for _ in ()).throw(RuntimeError("server down")),
        )
        monkeypatch.setattr(mlflow_patches, "_finish_run", statuses.append)
        mlflow_patches._finalize(None, "FINISHED")
        assert statuses == ["FINISHED"]

    def test_nothing_enabled_means_mlflow_is_never_imported(self, monkeypatch, tmp_path):
        """The no-op path must not reach for MLflow -- which is also what lets
        this suite run without it installed."""
        monkeypatch.setattr(mlflow_patches.options, "flag", lambda path, default=False: False)
        monkeypatch.setitem(sys.modules, "mlflow", None)  # an import would raise
        mlflow_patches._upload_artifacts(str(tmp_path))


class TestSetupFailureDoesNotOrphanARun:
    """config.build() may have started the run before the next step failed.

    Exercised through the real ``install()`` wrapper, not a copy of it: a test
    that rebuilds the logic would keep passing after the shipped path broke.
    """

    def test_a_failure_after_the_run_starts_ends_it_failed(self, fake_recipe_class, monkeypatch):
        """Left open, MLflow's atexit closes it FINISHED -- an empty run
        claiming success, worse evidence than no run at all because nothing
        about it says it never trained.
        """
        fake_recipe_class.calls = []
        ended = []
        monkeypatch.setattr(mlflow_patches, "_start_run", lambda r: (_ for _ in ()).throw(ValueError("boom")))
        monkeypatch.setattr(mlflow_patches, "_finish_run", ended.append)

        assert mlflow_patches.install() is True
        assert fake_recipe_class().run_train_validation_loop() == "done"
        assert fake_recipe_class.calls == ["ran"]  # training still ran, untracked
        assert ended == ["FAILED"]  # and the orphan was closed honestly

    def test_a_clean_untracked_run_does_not_invent_a_failed_run(self, fake_recipe_class, monkeypatch):
        """_start_run returning None is "tracking is off", not "it broke"."""
        fake_recipe_class.calls = []
        ended = []
        monkeypatch.setattr(mlflow_patches, "_start_run", lambda r: None)
        monkeypatch.setattr(mlflow_patches, "_finish_run", ended.append)

        assert mlflow_patches.install() is True
        assert fake_recipe_class().run_train_validation_loop() == "done"
        assert ended == []


class TestKilledHandler:
    """SIGTERM must still kill the process after it is recorded as KILLED."""

    def test_default_disposition_is_restored_and_re_raised(self, monkeypatch):
        """SIG_DFL is not callable, and returning here would swallow the signal.

        The handler is installed on rank 0 only, so a swallowed SIGTERM reaps
        every other rank and leaves rank 0 training until the collective times
        out. The non-callable branch must restore the default and re-raise.
        """
        import signal

        calls = {"killed": 0, "restored": [], "raised": []}
        fake = types.ModuleType("nemo_automodel.components.loggers.mlflow_utils")
        fake.end_mlflow_active_run_as_killed = lambda: calls.__setitem__("killed", calls["killed"] + 1)
        for name in (
            "nemo_automodel",
            "nemo_automodel.components",
            "nemo_automodel.components.loggers",
        ):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "nemo_automodel.components.loggers.mlflow_utils", fake)

        installed = {}
        monkeypatch.setattr(signal, "getsignal", lambda s: signal.SIG_DFL)
        monkeypatch.setattr(
            signal, "signal", lambda s, h: (installed.__setitem__(s, h), calls["restored"].append(h))[0]
        )
        monkeypatch.setattr(mlflow_patches.os, "kill", lambda pid, sig: calls["raised"].append(sig))

        mlflow_patches._install_killed_handler()
        handler = installed[signal.SIGTERM]
        handler(signal.SIGTERM, None)

        assert calls["killed"] == 1
        assert signal.SIG_DFL in calls["restored"]  # default put back
        assert calls["raised"] == [signal.SIGTERM]  # and the signal re-raised

    def test_a_base_exception_while_recording_still_terminates(self, monkeypatch):
        """Termination is in a `finally`, so no exception type can skip it.

        A second signal arriving mid-handler raises KeyboardInterrupt, which an
        `except Exception` does not catch. If the handoff were guarded by that
        except rather than a finally, the process would survive the SIGTERM it
        was sent -- on rank 0 only, so every other rank exits and rank 0 trains
        on until the collective times out.
        """
        import signal

        raised = []
        fake = types.ModuleType("nemo_automodel.components.loggers.mlflow_utils")

        def explode():
            raise KeyboardInterrupt("a second signal landed mid-handler")

        fake.end_mlflow_active_run_as_killed = explode
        for name in (
            "nemo_automodel",
            "nemo_automodel.components",
            "nemo_automodel.components.loggers",
        ):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "nemo_automodel.components.loggers.mlflow_utils", fake)

        installed = {}
        monkeypatch.setattr(signal, "getsignal", lambda s: signal.SIG_DFL)
        monkeypatch.setattr(signal, "signal", lambda s, h: installed.setdefault(s, h))
        monkeypatch.setattr(mlflow_patches.os, "kill", lambda pid, sig: raised.append(sig))

        mlflow_patches._install_killed_handler()
        with pytest.raises(KeyboardInterrupt):
            installed[signal.SIGTERM](signal.SIGTERM, None)

        # The KeyboardInterrupt propagates, AND the signal was handed on first.
        assert raised == [signal.SIGTERM]

    def test_a_real_previous_handler_is_chained_and_not_re_raised(self, monkeypatch):
        import signal

        seen = []
        fake = types.ModuleType("nemo_automodel.components.loggers.mlflow_utils")
        fake.end_mlflow_active_run_as_killed = lambda: seen.append("killed")
        for name in (
            "nemo_automodel",
            "nemo_automodel.components",
            "nemo_automodel.components.loggers",
        ):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "nemo_automodel.components.loggers.mlflow_utils", fake)

        previous = lambda signum, frame: seen.append("previous")  # noqa: E731
        installed = {}
        monkeypatch.setattr(signal, "getsignal", lambda s: previous)
        monkeypatch.setattr(signal, "signal", lambda s, h: installed.__setitem__(s, h))
        monkeypatch.setattr(mlflow_patches.os, "kill", lambda *a: seen.append("RE-RAISED"))  # must not happen

        mlflow_patches._install_killed_handler()
        installed[signal.SIGTERM](signal.SIGTERM, None)
        assert seen == ["killed", "previous"]


class TestPatchOrdering:
    """The train loop is claimed by two patches with incompatible mechanisms."""

    def test_runs_after_the_source_rewriting_host_sync_patch(self):
        """Ordering against deferred_host_sync is load-bearing, not cosmetic.

        This patch WRAPS run_train_validation_loop in a closure over ``original``;
        deferred_host_sync REWRITES THAT METHOD'S SOURCE, and a rebuilt method
        cannot see an enclosing function's variables. Wrapping first makes the
        rewrite fail silently, so the loop's loss/grad-norm host syncs stop being
        deferred and every tracked run pays for them.
        """
        from primus.core.patches.patch_registry import PatchRegistry

        by_id = {p.id: p for p in PatchRegistry.iter_patches("automodel", "before_train")}
        mlflow_patch = by_id["automodel.mlflow"]
        host_sync = by_id["automodel.training.deferred_host_sync"]

        assert mlflow_patch.priority > host_sync.priority, (
            f"automodel.mlflow (priority {mlflow_patch.priority}) must run AFTER "
            f"automodel.training.deferred_host_sync (priority {host_sync.priority}), "
            "or the source rewrite fails and host syncs stop being deferred"
        )


class TestTraceLensOutputFormat:
    """The default must not need an optional dependency."""

    def test_defaults_to_csv_not_xlsx(self):
        """xlsx goes through openpyxl, and TraceLens does not raise when it is
        missing -- it PROMPTS. A training job has no terminal, so the read hits
        EOF and report generation dies on every rank."""
        options.load(SimpleNamespace())
        assert mlflow_patches._tracelens_format() == "csv"

    def test_an_unknown_format_falls_back_to_csv(self):
        options.load(SimpleNamespace(primus_mlflow={"tracelens_output_format": "parquet"}))
        assert mlflow_patches._tracelens_format() == "csv"

    def test_xlsx_falls_back_when_openpyxl_is_missing(self, monkeypatch):
        """Asked for explicitly, but the dependency decides -- never a prompt."""
        import builtins

        real = builtins.__import__

        def no_openpyxl(name, *a, **k):
            if name == "openpyxl":
                raise ImportError("not installed")
            return real(name, *a, **k)

        options.load(SimpleNamespace(primus_mlflow={"tracelens_output_format": "xlsx"}))
        monkeypatch.setattr(builtins, "__import__", no_openpyxl)
        assert mlflow_patches._tracelens_format() == "csv"

    def test_every_module_config_pins_the_format(self):
        """A default is not enough if a config can silently omit it."""
        import yaml

        root = Path(__file__).resolve().parents[4] / "primus/configs/modules/automodel"
        for name in ("pre_trainer", "flux_synth_pre_trainer", "wan_synthetic_pre_trainer"):
            cfg = yaml.safe_load((root / f"{name}.yaml").read_text())
            section = cfg.get("primus_mlflow")
            assert section is not None, f"{name}.yaml has no primus_mlflow block"
            assert section.get("tracelens_output_format") == "csv", f"{name}.yaml"


class TestUploadDefaults:
    """Logs are evidence; traces are bulk. They do not get the same default."""

    def test_logs_default_on_everywhere(self):
        """A tracked run with no logs attached is hard to debug and harder to
        cite: the log is where the [TRAIN] lines, the patch results and any
        warning live. Pinned in the code default and in every module config, so
        neither can drift from the other."""
        import inspect

        import yaml

        src = inspect.getsource(mlflow_patches._upload_artifacts)
        assert 'upload_logs", True' in src, "code default for upload_logs must be True"

        root = Path(__file__).resolve().parents[4] / "primus/configs/modules/automodel"
        for name in ("pre_trainer", "flux_synth_pre_trainer", "wan_synthetic_pre_trainer"):
            cfg = yaml.safe_load((root / f"{name}.yaml").read_text())["primus_mlflow"]
            assert cfg["upload_logs"] is True, f"{name}.yaml: upload_logs must default true"
            # Bulk artifacts keep the opposite default.
            assert cfg["upload_traces"] is False, f"{name}.yaml"
            assert cfg["upload_tracelens_report"] is False, f"{name}.yaml"
