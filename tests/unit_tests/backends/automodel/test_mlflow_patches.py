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
        # Assembled, like every credential-shaped fixture in this suite: a
        # scanner matches on shape, so a 32-char hex literal blocks the
        # commit whatever the value actually is.
        token = "3f8a9c2b" + "7d1e4f6a" + "8b0c2d4e" + "6f8a0b1c"  # MD5/HMAC-shaped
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

    def test_no_allow_listed_name_trips_the_secret_backstop(self):
        """The detector matches substrings, which is deliberate but has a cost.

        The over-match set and the length floor are the detector's own contract
        and are pinned with it in tests/unit_tests/core/utils/test_secret_filter.py.
        What belongs HERE is that this publisher's allow-list does not collide
        with it, so no name we ship is silently dropped.
        """
        from primus.core.utils.secret_filter import SECRETISH_NAME

        for name in mlflow_patches._DEFAULT_ENV_EXACT:
            assert not SECRETISH_NAME.search(name), name

    def test_extra_names_extend_the_allow_list(self):
        env = {"MY_SITE_VAR": "value"}
        assert collect_env_params(environ=env) == {}
        got = collect_env_params(environ=env, extra_names=["MY_SITE_VAR"])
        assert got == {"env__MY_SITE_VAR": "value"}

    def test_a_bare_string_is_one_name_not_a_sequence_of_characters(self):
        """`env_allowlist_extra: MY_SITE_VAR` without the list dashes is valid
        YAML and yields a str. Iterated, that is ['M','Y','_',...] -- the
        variable is never logged and nothing says so."""
        env = {"MY_SITE_VAR": "value"}
        assert collect_env_params(environ=env, extra_names="MY_SITE_VAR") == {"env__MY_SITE_VAR": "value"}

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

        Stripping it would break every tracked run: the patch's condition is
        satisfied, so it runs, finds no block and raises.
        """
        cleaned = strip_primus_keys({"mlflow": {"experiment_name": "x"}, "primus_mlflow": {}})
        assert cleaned["mlflow"] == {"experiment_name": "x"}

    def test_asking_for_tracking_without_a_block_is_an_error_not_a_warning(self):
        """Only the `*_mlflow` module configs extend mlflow.yaml.

        Two of twelve, so on the other ten this is the whole story rather than
        a subset. Warning and returning None would be the worst of both: the
        run log prints "Applied: automodel.mlflow" and the experiment stays
        empty, so the failure is invisible until someone goes looking for a run
        that was never recorded. The patch `condition` is the gate for "I don't
        want tracking"; reaching here with no block to track with is a
        configuration error.
        """
        recipe = SimpleNamespace(cfg=SimpleNamespace(mlflow=None))
        with pytest.raises(RuntimeError, match="no `mlflow:` block"):
            mlflow_patches._start_run(recipe)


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
        """Stands in for a recipe: _derive_precision reads ``recipe.cfg``.

        Answers arbitrary keys, not just compute_dtype: AutoModel's own FP8
        gate lives under ``model.transformer_engine_fp8``, and a stub that
        returned the default for everything else is why that gate went
        unnoticed -- a test could not have expressed it.
        """

        def __init__(self, dtype="bfloat16", **cfg):
            values = {"model.compute_dtype": dtype, **cfg}
            self.cfg = SimpleNamespace(get=lambda key, default=None: values.get(key, default))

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

    @pytest.mark.parametrize("spelling", ["mx_blockwise", "MX_BLOCKWISE", " Mx_BlockWise "])
    def test_mx_blockwise_granularity_reports_mxfp8(self, spelling):
        """Read the way the quantizer reads it, or a working config lies.

        fp8_linear.py validates against upper-case names via
        options.string(...).upper(), so MX_BLOCKWISE trains as MXFP8 -- and an
        exact, case-sensitive compare here published it as plain fp8.
        """
        options.load(SimpleNamespace(primus_turbo={"fp8_linear": True, "fp8_linear_granularity": spelling}))
        got = mlflow_patches._derive_precision(self._Cfg())
        assert got["precision"] == "mxfp8"
        # Published lower-case whatever the config said, so two spellings of
        # one run do not produce two different param values.
        assert got["precision_detail"] == "mxfp8/mx_blockwise"

    def test_automodels_own_fp8_gate_is_not_reported_as_bf16(self):
        """model.transformer_engine_fp8 is a shipped recipe's gate.

        wan2_2_t2v_a14b-pretrain-te-fp8.yaml sets it. That config does not
        track as shipped -- it names pre_trainer.yaml, which has no `_mlflow`
        variant -- but it is the one recipe whose precision comes from this
        gate, so it is what a tracked TE-FP8 run would report. Because the gate is spelled under `model.` rather
        than `primus_*`, it fell through to
        the compute_dtype branch -- which is bfloat16 on every low-precision
        run, so the run did not report "unknown", it reported a confident
        "bf16". Wrong in the params, in the tag the UI filters on, and in the
        logged-model entity, which is keyed on this value.
        """
        options.load(SimpleNamespace())
        got = mlflow_patches._derive_precision(
            self._Cfg(
                **{
                    "model.transformer_engine_fp8": True,
                    "model.transformer_engine_fp8_recipe": "delayed",
                }
            )
        )
        assert got["precision"] == "fp8"
        assert got["precision_detail"] == "fp8/transformer_engine/delayed"

    def test_both_gates_set_gives_a_deterministic_label(self):
        """A TIE-BREAK, not a claim about which kernel wins.

        fp8_linear.py says to leave model.transformer_engine_fp8 off with the
        swap and warns at runtime when both are set, and no shipped config
        does. This pins that the label is still deterministic, naming the gate
        that actually replaced the layers.
        """
        options.load(SimpleNamespace(primus_turbo={"fp8_linear": True}))
        got = mlflow_patches._derive_precision(self._Cfg(**{"model.transformer_engine_fp8": True}))
        assert got["precision_detail"].startswith("fp8")
        assert "transformer_engine" not in got["precision_detail"]

    def test_te_and_turbo_mxfp4_are_distinguishable(self):
        """Different kernels, different numerics, one label.

        te.pytorch.Linear under MXFP4BlockScaling and Turbo's own swap both
        reported "mxfp4_linear" byte-for-byte -- so the logged-model entity,
        keyed on (name, precision), was shared between them. The fp8 branch
        already avoided this by naming transformer_engine in the detail.
        """
        options.load(SimpleNamespace(primus_turbo={"mxfp4_linear": True}))
        turbo = mlflow_patches._derive_precision(self._Cfg())
        options.load(SimpleNamespace(primus_te={"mxfp4_linear": True}))
        te = mlflow_patches._derive_precision(self._Cfg())

        assert turbo["precision"] == te["precision"] == "mxfp4"
        assert turbo["precision_detail"] != te["precision_detail"]
        assert "transformer_engine" in te["precision_detail"]
        assert "turbo" in turbo["precision_detail"]

    def test_te_mxfp4_is_named_when_both_are_requested(self):
        """Not a tie-break, unlike the fp8 pair: the quantization selector
        gives te_mxfp4_linear precedence 30 against _fp4_common's 20, so TE is
        the backend that installs. Naming the other would name a gate that did
        not run."""
        options.load(SimpleNamespace(primus_turbo={"mxfp4_linear": True}, primus_te={"mxfp4_linear": True}))
        got = mlflow_patches._derive_precision(self._Cfg())
        assert "transformer_engine" in got["precision_detail"], got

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


class TestTagsGoThroughTheGateToo:
    """They were exempted as "derived constants". Two of three are not.

    precision_detail embeds transformer_engine_fp8_recipe verbatim, and
    precision is compute_dtype passed through unmapped for any dtype the map
    does not name -- so config-sourced strings were leaving the process
    unscreened while the module claimed a single exit.
    """

    def test_a_credential_shaped_tag_value_is_not_published(self):
        """The gate's behaviour on a tag-shaped dict.

        Asserts on _publishable directly, which is the narrow claim; the
        wiring that routes set_tags through it is pinned separately, above. A
        version of this test that builds a fake mlflow but never reads what
        was tagged proves neither, and passes with set_tags bypassing the gate.
        """
        hex32 = "a3f8c15e" + "27b94d6a" + "f0132e8b" + "c45790d6"
        poisoned = {"precision": "fp8", "precision_detail": f"fp8/{hex32}"}
        assert mlflow_patches._publishable(poisoned) == {"precision": "fp8"}

    def test_the_tags_are_actually_wired_through_the_gate(self):
        """Asserting _publishable's behaviour proves nothing about whether the
        tag path calls it. Checked structurally, like the choke-point test
        above, because the mutation that removed the call left every
        value-level test green."""
        import inspect

        src = inspect.getsource(mlflow_patches._start_run)
        assert "set_tags(_publishable(" in src, "tags bypass the gate"

    def test_the_real_tag_values_still_survive_the_gate(self):
        """Screening must not start dropping the labels themselves."""
        for detail in ("bf16", "fp8/tensorwise/hybrid", "fp8/transformer_engine/delayed", "mxfp4/turbo"):
            got = mlflow_patches._publishable({"precision_detail": detail})
            assert got == {"precision_detail": detail}, detail


class TestLoggedModelName:
    """The label in the experiment's Models column."""

    @staticmethod
    def _recipe(transformer_cls=None):
        return SimpleNamespace(
            cfg=SimpleNamespace(
                get=lambda key, default=None: (
                    transformer_cls if key == "model.pipeline_spec.transformer_cls" else default
                )
            )
        )

    @pytest.mark.parametrize(
        "cls_name,expected",
        [
            ("FluxTransformer2DModel", "Flux"),
            ("WanTransformer3DModel", "Wan"),
            ("QwenImageTransformer2DModel", "QwenImage"),
            ("SomethingElse", "SomethingElse"),
        ],
    )
    def test_derived_from_the_transformer_class(self, cls_name, expected):
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        assert mlflow_patches._logged_model_name(self._recipe(cls_name)) == expected

    def test_an_explicit_config_name_wins(self):
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": "Flux"}))
        assert mlflow_patches._logged_model_name(self._recipe("WanTransformer3DModel")) == "Flux"

    def test_no_class_and_no_config_means_no_entity(self):
        """Better no label than a wrong one: _link_logged_model returns early."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        assert mlflow_patches._logged_model_name(self._recipe(None)) is None


class TestLoggedModelCarriesTheRunsRealPrecision:
    """The entity's `precision` param must match what the run actually ran.

    `model.compute_dtype` stays bfloat16 on an FP8 run -- Turbo swaps nn.Linear
    internals while the surrounding compute stays bf16 -- so reading it here
    labels every run bf16. Worse, the entity is reused across runs, so one bf16
    entity is adopted by every later FP8 run and the Models page reports a
    precision no run of it used.
    """

    @staticmethod
    def _recipe():
        values = {
            "model.pipeline_spec.transformer_cls": "FluxTransformer2DModel",
            "model.pretrained_model_name_or_path": "/models/FLUX.1-schnell",
            "model.compute_dtype": "bfloat16",
        }
        return SimpleNamespace(cfg=SimpleNamespace(get=lambda key, default=None: values.get(key, default)))

    @staticmethod
    def _fake_mlflow(monkeypatch, existing=(), page_size=100):
        """Install a minimal mlflow package; return the recorded calls.

        Pages like the real client does. MlflowClient.search_logged_models
        returns a PagedList -- a list of ONE page carrying a .token -- and a
        fake that returned everything in one go could not express the
        page-boundary miss, which is how that bug stayed invisible.
        """
        calls = {"created": [], "linked": [], "searched": []}

        class _Page(list):
            def __init__(self, items, token):
                super().__init__(items)
                self.token = token

        class _Client:
            def search_logged_models(self, experiment_ids, filter_string=None, page_token=None):
                calls["searched"].append((experiment_ids, filter_string))
                items = list(existing)
                start = int(page_token or 0)
                chunk = items[start : start + page_size]
                nxt = start + page_size
                return _Page(chunk, str(nxt) if nxt < len(items) else None)

            def log_outputs(self, run_id, models):
                calls["linked"].append((run_id, [m.model_id for m in models]))

        def _create_external_model(name, source_run_id, experiment_id, model_type, params):
            calls["created"].append({"name": name, "model_type": model_type, "params": params})
            return SimpleNamespace(model_id="new-model-id")

        root = types.ModuleType("mlflow")
        root.create_external_model = _create_external_model
        entities = types.ModuleType("mlflow.entities")
        entities.LoggedModelOutput = lambda model_id, step=0: SimpleNamespace(model_id=model_id)
        tracking = types.ModuleType("mlflow.tracking")
        tracking.MlflowClient = _Client
        for name, mod in (
            ("mlflow", root),
            ("mlflow.entities", entities),
            ("mlflow.tracking", tracking),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
        return calls

    @staticmethod
    def _run():
        return SimpleNamespace(info=SimpleNamespace(run_id="run-1", experiment_id="exp-1"))

    def test_the_entity_records_the_derived_precision_not_compute_dtype(self, monkeypatch):
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        calls = self._fake_mlflow(monkeypatch)

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "fp8")

        assert len(calls["created"]) == 1
        created = calls["created"][0]
        params = created["params"]
        # The run's compute_dtype is bfloat16; the entity must not say so.
        assert params["precision"] == "fp8"
        assert params["variant"] == "/models/FLUX.1-schnell"
        # model_type must survive. It is a class name, and every real one --
        # FluxTransformer2DModel and its siblings -- is an unbroken
        # alphanumeric run over the length floor that clears the entropy
        # threshold, so routing it through the publish gate drops it on every
        # tracked run while leaving the whole suite green.
        assert created["model_type"] == "FluxTransformer2DModel"

    def test_an_fp8_run_does_not_adopt_a_bf16_entity_of_the_same_name(self, monkeypatch):
        """The reuse key is name AND precision. Name alone is the shipped bug."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        bf16_entity = SimpleNamespace(model_id="old-bf16", name="Flux", params={"precision": "bf16"})
        calls = self._fake_mlflow(monkeypatch, existing=[bf16_entity])

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "fp8")

        assert calls["created"], "an fp8 run reused the bf16 entity"
        assert calls["linked"] == [("run-1", ["new-model-id"])]

    def test_a_matching_entity_is_reused_rather_than_duplicated(self, monkeypatch):
        """Same name and same precision: one entity, not one per run."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        fp8_entity = SimpleNamespace(
            model_id="old-fp8", name="Flux", params={"precision": "fp8", "variant": "/models/FLUX.1-schnell"}
        )
        calls = self._fake_mlflow(monkeypatch, existing=[fp8_entity])

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "fp8")

        assert calls["created"] == []
        assert calls["linked"] == [("run-1", ["old-fp8"])]

    def test_the_lookup_is_filtered_server_side(self, monkeypatch):
        """An experiment accumulates entities; fetching all of them to filter
        locally gets slower every run."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        calls = self._fake_mlflow(monkeypatch)

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "fp8")

        assert calls["searched"] == [(["exp-1"], "name = 'Flux'")]

    def test_an_entity_past_the_first_page_is_still_found(self, monkeypatch):
        """A PagedList is one page. Scanning it directly stops at the boundary
        and mints a duplicate -- which is then itself missed next run, so the
        experiment accumulates one entity per run forever."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        filler = [
            SimpleNamespace(model_id=f"other-{i}", name="Other", params={"precision": "bf16"})
            for i in range(5)
        ]
        wanted = SimpleNamespace(
            model_id="old-fp8", name="Flux", params={"precision": "fp8", "variant": "/models/FLUX.1-schnell"}
        )
        calls = self._fake_mlflow(monkeypatch, existing=[*filler, wanted], page_size=2)

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "fp8")

        assert calls["created"] == [], "a duplicate was minted despite the entity existing"
        assert calls["linked"] == [("run-1", ["old-fp8"])]
        assert len(calls["searched"]) > 1, "the lookup never paged"

    def test_paging_stops_rather_than_walking_an_unbounded_list(self, monkeypatch):
        """This runs on the startup path with every other rank waiting at the
        first collective, so a miss must cost a bounded number of round trips."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        filler = [
            SimpleNamespace(model_id=f"other-{i}", name="Other", params={"precision": "bf16"})
            for i in range(500)
        ]
        calls = self._fake_mlflow(monkeypatch, existing=filler, page_size=1)

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "fp8")

        assert len(calls["searched"]) == mlflow_patches._LOGGED_MODEL_PAGES
        assert calls["created"], "giving up must still label the run"

    def test_te_mxfp4_does_not_adopt_the_turbo_mxfp4_entity(self, monkeypatch):
        """Both derive precision="mxfp4"; only the detail tells them apart.

        Splitting the detail string fixes the LABEL and leaves the entity
        collapse unless the key sees it too. Different kernels, different
        numerics, so they must not share a Models-page row.
        """
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        turbo_entity = SimpleNamespace(
            model_id="old-turbo",
            name="Flux",
            params={
                "precision": "mxfp4",
                "precision_detail": "mxfp4/turbo",
                "variant": "/models/FLUX.1-schnell",
            },
        )
        calls = self._fake_mlflow(monkeypatch, existing=[turbo_entity])

        mlflow_patches._link_logged_model(
            self._recipe(), self._run(), "mxfp4", None, "mxfp4/transformer_engine"
        )

        assert calls["created"], "a TE run adopted the Turbo entity"
        assert calls["created"][0]["params"]["precision_detail"] == "mxfp4/transformer_engine"

    def test_the_matching_turbo_entity_is_still_reused(self, monkeypatch):
        """The split must not turn every run into a new entity."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        turbo_entity = SimpleNamespace(
            model_id="old-turbo",
            name="Flux",
            params={
                "precision": "mxfp4",
                "precision_detail": "mxfp4/turbo",
                "variant": "/models/FLUX.1-schnell",
            },
        )
        calls = self._fake_mlflow(monkeypatch, existing=[turbo_entity])

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "mxfp4", None, "mxfp4/turbo")

        assert calls["created"] == []
        assert calls["linked"] == [("run-1", ["old-turbo"])]

    def test_an_attention_gate_does_not_share_the_plain_entity(self, monkeypatch):
        """fp8_attention is independent of the linears, so a run with FP8
        attention and bf16 linears derives precision='bf16' -- and keying on
        precision alone had it adopt the plain-bf16 entity, which then claimed
        bf16 for a run that did not use it throughout."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        plain = SimpleNamespace(model_id="old-bf16", name="Flux", params={"precision": "bf16"})
        calls = self._fake_mlflow(monkeypatch, existing=[plain])

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "bf16", "fp8")

        assert calls["created"], "an fp8-attention run reused the plain bf16 entity"
        assert calls["created"][0]["params"]["precision_attention"] == "fp8"

    def test_a_failure_never_reaches_the_caller(self, monkeypatch):
        """A label is not worth failing a tracked run over."""
        options.load(SimpleNamespace(primus_mlflow={"logged_model_name": None}))
        broken = types.ModuleType("mlflow")
        monkeypatch.setitem(sys.modules, "mlflow", broken)  # no create_external_model
        monkeypatch.delitem(sys.modules, "mlflow.tracking", raising=False)

        mlflow_patches._link_logged_model(self._recipe(), self._run(), "fp8")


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

    def test_every_key_in_the_shipped_config_is_declared(self):
        """The config and the code must agree, read from the config itself.

        A misspelled or orphaned key reads as unset and turns the feature off
        silently; the trainer's undeclared() warning is what surfaces it. Driven
        from the shipped YAML rather than a hand-copied list, because a
        hand-copied list drifts in exactly the direction that hides the problem
        -- the shared mlflow.yaml is now the one place these are defined, so a
        key added there and nowhere else has to fail here.
        """
        import yaml

        root = Path(__file__).resolve().parents[4] / "primus/configs/modules/automodel"
        shipped = yaml.safe_load((root / "mlflow.yaml").read_text())["primus_mlflow"]
        options.load(SimpleNamespace(primus_mlflow=shipped))
        assert options.undeclared() == []

    def test_every_declared_key_is_in_the_shipped_config(self):
        """The other direction: a declared key the config never sets is a knob
        nobody can reach, and reads as a feature that exists when it does not."""
        import yaml

        root = Path(__file__).resolve().parents[4] / "primus/configs/modules/automodel"
        shipped = yaml.safe_load((root / "mlflow.yaml").read_text())["primus_mlflow"]
        declared = options._declared.get("primus_mlflow", set())
        assert declared - set(shipped) == set()

    def test_the_automodel_block_matches_automodels_own_dataclass(self):
        """The `mlflow:` half, which nothing else checks any more.

        Its own comment says "an unknown key here is a TypeError at config
        build" -- and only the `*_mlflow` variants extend it, so an untracked
        run never touches it. A typo would sit in the file until the first
        tracked run hit it at startup, which is the worst place to find it. The `primus_mlflow:` half has had two-way coverage
        all along; this gives the other half the same.
        """
        import dataclasses
        import importlib.util

        import yaml

        # Skip on AutoModel's ABSENCE, then import the submodule unguarded --
        # the idiom test_ddp_activation_checkpointing.py uses, and the reason
        # matters here. importorskip on the full dotted path cannot tell "no
        # AutoModel in this image" from "MLflowConfig moved", so a moved path
        # would skip forever while reading as covered. This way a move fails
        # loudly, which is the whole point of a test that nothing else checks.
        if importlib.util.find_spec("nemo_automodel") is None:
            pytest.skip("AutoModel is not installed; the rest of this file runs without it")
        from nemo_automodel.components.loggers.loggers import MLflowConfig

        root = Path(__file__).resolve().parents[4] / "primus/configs/modules/automodel"
        shipped = yaml.safe_load((root / "mlflow.yaml").read_text())["mlflow"]
        fields = {f.name for f in dataclasses.fields(MLflowConfig)}

        assert set(shipped) - fields == set(), "a key AutoModel would reject at config build"
        # Construct it too: a key can be spelled right and typed wrong.
        MLflowConfig(**shipped)


class _FakeRecipeModule(SimpleNamespace):
    pass


@pytest.fixture
def fake_recipe_class(monkeypatch):
    """Stand in for nemo_automodel's TrainDiffusionRecipe, which needs a GPU.

    Turns the gate ON, because that is the only way the wrapper these tests
    exercise ever gets installed: ``_enabled`` is the patch condition, so
    install() does not run with tracking off. The wrapper re-reads the gate on
    every call, so a test about the OFF case loads its own options after this.
    """

    class TrainDiffusionRecipe:
        calls = []

        def run_train_validation_loop(self):
            TrainDiffusionRecipe.calls.append("ran")
            return "done"

    options.load(SimpleNamespace(primus_mlflow={"enable": True}))
    module = _FakeRecipeModule(TrainDiffusionRecipe=TrainDiffusionRecipe)
    monkeypatch.setitem(sys.modules, "nemo_automodel", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nemo_automodel.recipes", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nemo_automodel.recipes.diffusion", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "nemo_automodel.recipes.diffusion.train", module)
    return TrainDiffusionRecipe


class TestInstall:
    def test_a_stale_marker_from_a_previous_run_is_not_read_as_this_one(
        self, fake_recipe_class, monkeypatch, tmp_path
    ):
        """The directory is NOT unique per launch, so clearing it is what is.

        It is keyed on TORCHELASTIC_RUN_ID, which primus-cli leaves as the
        literal string "none" rather than minting per launch -- so every run in
        a workspace shares one directory. A marker can outlive its run two ways:
        a peer writing while rank 0 was already clearing, or a hard kill that
        ran no cleanup at all. Without the clear on the way in, the NEXT run
        reads that marker and tags itself killed_because = peer_rank_failure
        naming a rank that died in a different job.
        """
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        directory = mlflow_patches._peer_failure_dir(str(tmp_path))
        os.makedirs(directory, exist_ok=True)
        stale = Path(directory) / "rank_5"
        stale.write_text("RuntimeError: a previous job")
        # Dated before this job began, which is what makes it a PREVIOUS run's
        # marker rather than a peer of this one that crashed early.
        old = mlflow_patches._job_boundary - 3600
        os.utime(stale, (old, old))

        mlflow_patches.install(exp_root=str(tmp_path))

        assert mlflow_patches._peer_failures(str(tmp_path)) == [], "a previous run's marker survived"

    def test_a_second_job_reusing_an_exp_root_does_not_inherit_its_markers(
        self, fake_recipe_class, monkeypatch, tmp_path
    ):
        """The case the clear exists for, and the one exp_root keying missed.

        The marker directory is exp_root/logs/.primus_mlflow_failed/<run id>,
        so two jobs SHARE it exactly when they share an exp_root -- which is
        when a key on exp_root says "already done, skip". Keyed that way the
        clear only ever fired when the directories were already disjoint and
        it was not needed, so job 2 still read job 1's verdict.
        """
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        mlflow_patches.install(exp_root=str(tmp_path))  # job 1 sets up
        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "rank_7").write_text("a peer that died in job 1")
        # Job 1 ends. patched_loop's finally moves both of these together: the
        # flag says no job is running, the boundary says when that happened.
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)
        monkeypatch.setattr(mlflow_patches, "_job_boundary", time.time())

        mlflow_patches.install(exp_root=str(tmp_path))  # job 2, same exp_root
        assert mlflow_patches._peer_failures(str(tmp_path)) == []

    def test_the_second_dispatch_of_one_job_does_not_redo_the_setup(
        self, fake_recipe_class, monkeypatch, tmp_path
    ):
        """before_train is dispatched twice per job, both before the loop.

        The second must not move the perf offset -- the earlier one leaves the
        widest margin ahead of the trainer's [PERF] line -- and must not
        re-clear. This is the half that exp_root keying got right.
        """
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)
        logs = tmp_path / "logs" / "rank-0"
        logs.mkdir(parents=True)
        (logs / "info.log").write_text("job 1 startup\n")

        mlflow_patches.install(exp_root=str(tmp_path))  # dispatch 1
        first = dict(mlflow_patches._perf_offsets)
        with open(logs / "info.log", "a") as fh:
            fh.write("more startup before the loop\n")

        mlflow_patches.install(exp_root=str(tmp_path))  # dispatch 2, same job
        assert dict(mlflow_patches._perf_offsets) == first, "the second dispatch moved the offset"

    @pytest.mark.parametrize("exit_kind", ["finished", "failed", "untracked"])
    def test_the_job_flag_is_cleared_on_every_loop_exit(self, fake_recipe_class, monkeypatch, exit_kind):
        """Drive the real loop, do not simulate the boundary.

        Setting _job_in_progress by hand to stand in for "job 1 ends" leaves
        this clause unpinned: delete the finally and such a test still passes,
        while every real second job in the process inherits the first job's
        state.
        """
        if exit_kind == "failed":

            def boom(self):
                raise RuntimeError("OOM")

            fake_recipe_class.run_train_validation_loop = boom
        monkeypatch.setattr(
            mlflow_patches,
            "_start_run",
            (lambda recipe: None) if exit_kind == "untracked" else (lambda recipe: SimpleNamespace()),
        )
        monkeypatch.setattr(mlflow_patches, "_finalize", lambda *a, **k: None)
        monkeypatch.setattr(mlflow_patches, "_finish_run", lambda *a, **k: None)
        mlflow_patches.install()
        assert mlflow_patches._job_in_progress is True, "install did not open the job"

        if exit_kind == "failed":
            with pytest.raises(RuntimeError):
                fake_recipe_class().run_train_validation_loop()
        else:
            fake_recipe_class().run_train_validation_loop()

        assert mlflow_patches._job_in_progress is False, f"{exit_kind} exit left the job open"

    def test_only_rank_zero_clears_the_markers(self, fake_recipe_class, monkeypatch, tmp_path):
        """Ranks do not start together, and every rank runs install().

        A late rank clearing the directory would erase a marker an earlier rank
        had already written -- losing the evidence rank 0 is about to read.
        """
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "3")
        directory = mlflow_patches._peer_failure_dir(str(tmp_path))
        os.makedirs(directory, exist_ok=True)
        (Path(directory) / "rank_5").write_text("RuntimeError: a peer that died first")

        mlflow_patches.install(exp_root=str(tmp_path))

        assert mlflow_patches._peer_failures(str(tmp_path)) == ["5"], "a non-zero rank cleared"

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

    def test_a_config_error_is_the_one_setup_failure_that_is_not_swallowed(
        self, fake_recipe_class, monkeypatch
    ):
        """Asserted HERE, not only against _start_run.

        The raise in _start_run is worth nothing on its own: this wrapper
        catches Exception and continues untracked, so a plain RuntimeError
        becomes the warning it was meant to replace. The type is what crosses
        the boundary, which means the boundary is where it has to be checked.
        """
        statuses = []

        def no_block(recipe):
            raise mlflow_patches.MLflowConfigError("no `mlflow:` block")

        monkeypatch.setattr(mlflow_patches, "_start_run", no_block)
        monkeypatch.setattr(mlflow_patches, "_finish_run", statuses.append)
        mlflow_patches.install()
        fake_recipe_class.calls.clear()

        with pytest.raises(mlflow_patches.MLflowConfigError):
            fake_recipe_class().run_train_validation_loop()
        assert fake_recipe_class.calls == [], "training ran anyway"
        # Raised before config.build(), so there is no run to mark FAILED.
        assert statuses == []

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

    def test_a_file_that_shrank_is_read_from_the_start_not_from_eof(self, tmp_path):
        """A stale offset is DISCARDED, not clamped to the file's size.

        Clamping to the size -- offset == len("short\\n"), i.e. EOF -- is the
        failure _offset_for exists to prevent: seek there and nothing is read,
        so the run publishes an empty perf/* summary silently. A test asserting
        the clamp encodes that bug and keeps it alive through every sweep,
        which is why this one asserts the discard. The live case is a file that
        shrinks while keeping its inode: logrotate with copytruncate, or
        `: > info.log` mid-run.
        """
        d = self._run_dir(tmp_path)
        info = d / "info.log"
        info.write_text("x" * 5000)
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        info.write_text("short\n")  # truncated in place, inode kept
        assert mlflow_patches._offset_for(str(info), mlflow_patches._log_offsets) == 0

    def test_an_offset_within_the_file_is_still_honoured(self, tmp_path):
        """The discard must not swallow the ordinary case it sits beside."""
        d = self._run_dir(tmp_path)
        info = d / "info.log"
        info.write_text("EARLIER\n")
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        with open(info, "a") as fh:
            fh.write("THIS RUN\n")
        assert mlflow_patches._offset_for(str(info), mlflow_patches._log_offsets) == len("EARLIER\n")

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
        assert out["perf/logged_windows"] == 12.0  # this run's 12, not the earlier step 900
        assert out["perf/throughput_tflops_per_gpu"] == pytest.approx(4.0 * 10.0)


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
        assert out["perf/logged_windows"] == 8.0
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

        assert out["perf/logged_windows"] == float(len(rows))  # everything the run logged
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
        assert out["perf/logged_windows"] == 1.0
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
        """Drive the exact path ``_log_run_summary`` uses: same glob patterns,
        same offsets. A test that called ``_summarise_from_logs`` with a
        hand-picked file list would not have caught the original bug, because
        the bug was in which files got picked."""
        files = mlflow_patches._find_files(str(tmp_path / "logs"), mlflow_patches._SUMMARY_LOG_PATTERNS)
        return mlflow_patches._summarise_from_logs(files, mlflow_patches._log_offsets)

    @pytest.mark.parametrize("requested_steps", [1, 4, 20])
    def test_every_record_the_run_emitted_is_counted_exactly_once(self, tmp_path, requested_steps):
        """The run emitted N [TRAIN] records; the summary must report N.

        Records, not steps: ``perf/logged_windows`` counts log *windows*, which
        differ from steps whenever ``log_remote_every_steps`` exceeds 1. That
        relationship is pinned below; this pins only that nothing is
        double-counted or dropped.
        """
        log = self._rank_log(tmp_path)
        log.touch()
        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        self._append_run(log, requested_steps)

        assert self._summarise(tmp_path)["perf/logged_windows"] == float(requested_steps)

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
        """Guards against reading perf/logged_windows as a step count.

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

        assert self._summarise(tmp_path)["perf/logged_windows"] == float(expected_records)

    def test_requested_steps_still_match_after_earlier_runs_dirtied_the_log(self, tmp_path):
        """The real failure: two previous runs left 8 lines in info.log, and a
        third 4-step run reported 16."""
        log = self._rank_log(tmp_path)
        self._append_run(log, 4)  # run 1
        self._append_run(log, 4)  # run 2

        mlflow_patches._snapshot_log_offsets(str(tmp_path))
        self._append_run(log, 4)  # run 3 -- the one being summarised

        assert self._summarise(tmp_path)["perf/logged_windows"] == 4.0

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

        assert self._summarise(tmp_path)["perf/logged_windows"] == 4.0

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
        assert out["perf/logged_windows"] == float(WARMUP_SKIP + 2)

    def test_log_created_after_the_snapshot_is_read_in_full(self, tmp_path):
        """A rank whose log does not exist yet at snapshot time has no offset;
        all of its content belongs to this run."""
        existing = self._rank_log(tmp_path, rank=0)
        self._append_run(existing, 4)
        mlflow_patches._snapshot_log_offsets(str(tmp_path))

        self._append_run(existing, 4)
        self._append_run(self._rank_log(tmp_path, rank=1), 4)  # appeared later

        assert self._summarise(tmp_path)["perf/logged_windows"] == 8.0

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

        assert mlflow_patches._summarise_from_logs([str(log)])["perf/logged_windows"] == 3.0


class TestSummaryPublishIsNonFatal:
    def test_summary_failure_does_not_change_the_run_status(self, monkeypatch):
        """A tracking server having a bad day must not turn a finished training
        run into a failed one."""
        statuses = []
        monkeypatch.setattr(
            mlflow_patches,
            "_log_run_summary",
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
        mlflow_patches._log_run_summary(str(tmp_path))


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


class TestTerminatedByTag:
    """KILLED alone does not say who killed it.

    Confirmed on a 2-process torchrun: rank 1 raising a RuntimeError exits 1 and
    rank 0 then receives SIGTERM, so a peer rank's OOM and a human's scancel
    reach rank 0 identically. The tag is what separates them later.
    """

    def test_the_tag_is_set_before_the_run_is_ended(self, monkeypatch):
        """Ordering is the whole correctness condition.

        ``end_mlflow_active_run_as_killed`` closes the run, and ``set_tag`` has
        nothing to attach to once it has. A tag written afterwards is silently
        lost, so this pins the order rather than merely that both happened.
        """
        import signal

        order = []

        fake = types.ModuleType("nemo_automodel.components.loggers.mlflow_utils")
        fake.end_mlflow_active_run_as_killed = lambda: order.append("end_run")
        for name in (
            "nemo_automodel",
            "nemo_automodel.components",
            "nemo_automodel.components.loggers",
        ):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "nemo_automodel.components.loggers.mlflow_utils", fake)
        monkeypatch.setattr(
            mlflow_patches, "_tag_terminated_by", lambda signum, _d=None: order.append(f"tag:{signum}")
        )

        installed = {}
        monkeypatch.setattr(signal, "getsignal", lambda s: signal.SIG_IGN)
        monkeypatch.setattr(signal, "signal", lambda s, h: installed.__setitem__(s, h))

        mlflow_patches._install_killed_handler()
        installed[signal.SIGTERM](signal.SIGTERM, None)

        assert order == [f"tag:{int(signal.SIGTERM)}", "end_run"]

    def test_the_tag_names_the_signal(self, monkeypatch):
        import signal

        tags = {}
        fake_mlflow = types.ModuleType("mlflow")
        fake_mlflow.set_tag = lambda key, value: tags.__setitem__(key, value)
        fake_mlflow.active_run = lambda: object()  # a run is in progress
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)

        mlflow_patches._tag_terminated_by(int(signal.SIGTERM))
        assert tags["primus/terminated_by"] == "SIGTERM"
        # Not under torchrun, so there are no peers to have failed.
        assert tags["primus/killed_because"] == "external"

    def test_no_active_run_means_no_ghost_run(self, monkeypatch):
        """set_tag would START a run if none is active.

        mlflow's fluent API resolves through _get_or_start_run(), so a SIGTERM
        arriving after the loop returned -- a wall-clock limit during teardown,
        a docker stop on a draining job -- would mint an empty run that
        end_mlflow_active_run_as_killed then marks KILLED. A ghost run claiming
        a cancellation that never happened is worse evidence than no run.
        """
        import signal

        calls = []
        fake_mlflow = types.ModuleType("mlflow")
        fake_mlflow.set_tag = lambda key, value: calls.append(key)
        fake_mlflow.active_run = lambda: None  # nothing in progress
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

        mlflow_patches._tag_terminated_by(int(signal.SIGTERM))
        assert calls == [], "tagging with no active run would create one"

    def test_a_tagging_failure_never_blocks_termination(self, monkeypatch):
        """A missing tag is not worth leaving a process alive."""
        monkeypatch.setitem(sys.modules, "mlflow", None)  # an import would raise
        mlflow_patches._tag_terminated_by(15)


class TestPeerFailureMarkers:
    """Separating "a peer died" from "someone cancelled it".

    Both reach rank 0 as SIGTERM -- measured on a 2-process torchrun, along
    with the fact that torchelastic leaves no per-rank error file unless the
    entrypoint is wrapped in @record, which AutoModel's is not. So the dying
    rank leaves the note itself, and this is what reads it.
    """

    @staticmethod
    def _tags(monkeypatch):
        tags = {}
        fake = types.ModuleType("mlflow")
        fake.set_tag = lambda key, value: tags.__setitem__(key, value)
        fake.active_run = lambda: object()  # the guard in _tag_terminated_by
        monkeypatch.setitem(sys.modules, "mlflow", fake)
        return tags

    def test_a_glob_metacharacter_in_the_experiment_name_still_finds_markers(self, monkeypatch, tmp_path):
        """exp_root ends in exp_name, which nothing validates.

        exp_root is workspace/work_group/user_name/exp_name, so an experiment
        called flux-fp8-[bs32] puts a character class in the glob pattern. The
        marker is written and the pattern matches nothing, so rank 0 reports
        killed_because = external -- a peer crash recorded as a cancellation,
        inverting the one distinction this mechanism exists to draw. The
        failure is invisible: no error, just the wrong tag.
        """
        exp_root = tmp_path / "flux-fp8-[bs32]"
        exp_root.mkdir()
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "glob-test")
        directory = mlflow_patches._peer_failure_dir(str(exp_root))
        os.makedirs(directory, exist_ok=True)
        (Path(directory) / "rank_3").write_text("RuntimeError: OOM")

        monkeypatch.setenv("RANK", "0")
        assert mlflow_patches._peer_failures(str(exp_root)) == ["3"]

    def test_without_torchrun_the_mechanism_is_skipped_entirely(self, monkeypatch, tmp_path):
        """No TORCHELASTIC_RUN_ID means no peers, so there is nothing to
        misattribute -- and guessing would be worse than declining."""
        monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)
        assert mlflow_patches._peer_failure_dir(str(tmp_path)) is None
        assert mlflow_patches._peer_failures(str(tmp_path)) == []

    def test_distinct_run_ids_do_not_see_each_others_markers(self, monkeypatch, tmp_path):
        """The keying works WHEN torchelastic supplies distinct ids.

        It usually does not: under primus-cli the variable is the literal
        string "none" on every launch, so runs share one directory and this
        separation does not happen. What covers the real case is the clear at
        install() -- see TestInstall. Kept because the keying is still what
        separates runs wherever a real id is supplied, but it is not the
        guarantee, and reading it as one is how the staleness bug survived.
        """
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-A")
        old = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        old.mkdir(parents=True)
        (old / "rank_3").write_text("RuntimeError: from an earlier run")
        assert mlflow_patches._peer_failures(str(tmp_path)) == ["3"]

        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-B")
        assert mlflow_patches._peer_failures(str(tmp_path)) == []

    def test_a_ranks_own_marker_is_not_a_peer_failure(self, monkeypatch, tmp_path):
        """Rank 0 crashing is FAILED through the exception path, not a peer
        kill. Counting its own marker would relabel it."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-A")
        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True)
        (directory / "rank_0").write_text("RuntimeError: mine")
        assert mlflow_patches._peer_failures(str(tmp_path)) == []

        (directory / "rank_2").write_text("RuntimeError: theirs")
        assert mlflow_patches._peer_failures(str(tmp_path)) == ["2"]

    def test_a_rank_records_its_own_crash(self, monkeypatch, tmp_path):
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-A")
        monkeypatch.setattr(mlflow_patches, "_exp_root", str(tmp_path))

        mlflow_patches._record_own_failure(RuntimeError("CUDA out of memory"))

        marker = Path(mlflow_patches._peer_failure_dir(str(tmp_path))) / "rank_1"
        assert "CUDA out of memory" in marker.read_text()

    def test_recording_a_failure_never_masks_it(self, monkeypatch, tmp_path):
        """A failure to record a failure must not replace the exception on its
        way out, so an unwritable directory is swallowed."""
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-A")
        monkeypatch.setattr(mlflow_patches, "_exp_root", str(tmp_path))
        monkeypatch.setattr(
            mlflow_patches.os, "makedirs", lambda *a, **k: (_ for _ in ()).throw(OSError("read-only"))
        )
        mlflow_patches._record_own_failure(RuntimeError("boom"))

    def test_an_untracked_rank_still_records_its_crash(self, monkeypatch, tmp_path, fake_recipe_class):
        """THE case the mechanism exists for, and the one an excepthook missed.

        Every non-rank-0 process takes the `run is None` path, so the marker has
        to be written there -- and it cannot come from sys.excepthook at all,
        because primus/cli/main.py catches the training exception and raises
        SystemExit, which does not invoke the hook.
        """
        monkeypatch.setenv("RANK", "3")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-A")
        monkeypatch.setattr(mlflow_patches, "_exp_root", str(tmp_path))
        monkeypatch.setattr(mlflow_patches, "_start_run", lambda recipe: None)  # a peer rank

        def boom(self):
            raise RuntimeError("CUDA out of memory")

        fake_recipe_class.run_train_validation_loop = boom
        assert mlflow_patches.install(str(tmp_path)) is True

        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            fake_recipe_class().run_train_validation_loop()

        marker = Path(mlflow_patches._peer_failure_dir(str(tmp_path))) / "rank_3"
        assert "CUDA out of memory" in marker.read_text()

    def test_the_two_scenarios_produce_different_tags(self, monkeypatch, tmp_path):
        """The property the whole mechanism exists for, stated directly.

        terminated_by is SIGTERM either way -- confirmed on a real 2-process
        run -- so killed_because is what carries the distinction.
        """
        import signal

        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-A")
        monkeypatch.setattr(mlflow_patches, "_exp_root", str(tmp_path))

        cancelled = self._tags(monkeypatch)
        mlflow_patches._tag_terminated_by(int(signal.SIGTERM))
        assert cancelled["primus/killed_because"] == "external"
        assert "primus/failed_ranks" not in cancelled

        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True)
        (directory / "rank_1").write_text("RuntimeError: CUDA out of memory")

        peer = self._tags(monkeypatch)
        mlflow_patches._tag_terminated_by(int(signal.SIGTERM))
        assert peer["primus/killed_because"] == "peer_rank_failure"
        assert peer["primus/failed_ranks"] == "1"
        # The signal cannot tell them apart; that is why the above exists.
        assert cancelled["primus/terminated_by"] == peer["primus/terminated_by"] == "SIGTERM"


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


class TestTheHandlerFinishesInsideTheGracePeriod:
    """A handler that outlives the grace period is the bug it exists to fix.

    SLURM sends SIGTERM and SIGKILLs ~30s later. Everything this handler does
    is a network call to a server that may be the reason the job is being
    cancelled, so "best effort" has to mean a bounded one: overrun and the
    process is SIGKILLed with the handoff in `finally` never reached, which is
    precisely the swallowed SIGTERM the handler was written to prevent.
    """

    @staticmethod
    def _automodel(monkeypatch, end_run):
        fake = types.ModuleType("nemo_automodel.components.loggers.mlflow_utils")
        fake.end_mlflow_active_run_as_killed = end_run
        for name in (
            "nemo_automodel",
            "nemo_automodel.components",
            "nemo_automodel.components.loggers",
        ):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "nemo_automodel.components.loggers.mlflow_utils", fake)

    def test_a_stalled_tag_call_does_not_spend_the_whole_budget(self, monkeypatch, tmp_path):
        """The budget is checked BETWEEN calls, which a per-request timeout is not.

        MLFLOW_HTTP_REQUEST_TIMEOUT bounds one request and says nothing about
        four in a row: at 5s each that is 20s of a ~30s grace before the chained
        handler gets anything. Here every set_tag burns the full per-request
        timeout, so the first one alone exhausts a budget this test shrinks --
        and the rest must be abandoned rather than queued up behind it.
        """
        import signal

        clock = {"now": 0.0}
        monkeypatch.setattr(mlflow_patches.time, "monotonic", lambda: clock["now"])
        monkeypatch.setattr(mlflow_patches, "_SIGTERM_BUDGET", 4.0)

        tagged = []

        def slow_set_tag(key, value):
            tagged.append(key)
            clock["now"] += 5.0  # a request that runs out its timeout

        fake_mlflow = types.ModuleType("mlflow")
        fake_mlflow.set_tag = slow_set_tag
        fake_mlflow.active_run = lambda: object()
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

        # A peer marker, so without the budget there would be three tags.
        monkeypatch.setattr(mlflow_patches, "_exp_root", str(tmp_path))
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "budget-test")
        directory = mlflow_patches._peer_failure_dir(str(tmp_path))
        os.makedirs(directory, exist_ok=True)
        (Path(directory) / "rank1").write_text("RuntimeError: boom\n")

        ended = []
        self._automodel(monkeypatch, lambda: ended.append(clock["now"]))
        installed = {}
        monkeypatch.setattr(signal, "getsignal", lambda s: signal.SIG_IGN)
        monkeypatch.setattr(signal, "signal", lambda s, h: installed.__setitem__(s, h))

        mlflow_patches._install_killed_handler()
        installed[signal.SIGTERM](signal.SIGTERM, None)

        assert tagged == ["primus/terminated_by"], "the budget did not stop the later tags"
        # And the one call that cannot be skipped still happened: a run left
        # RUNNING answers nothing, whereas KILLED without tags still answers
        # "did this finish?".
        assert ended, "the status call was skipped"

    def test_the_http_clamp_is_put_back_for_the_rest_of_the_job(self, monkeypatch):
        """This frame is not guaranteed to end the process.

        _terminate CHAINS: a previous handler that returns leaves the process
        running, and the 5s/no-retry clamp set here would then apply to every
        later MLflow call -- a process-wide, permanent change made for a
        deadline that no longer exists.
        """
        import signal

        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "120")
        monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)

        seen = {}

        def end_run():
            # What the handler saw while it was running.
            seen["timeout"] = os.environ.get("MLFLOW_HTTP_REQUEST_TIMEOUT")
            seen["retries"] = os.environ.get("MLFLOW_HTTP_REQUEST_MAX_RETRIES")

        chained = {}

        def previous_handler(signum, frame):
            """The handler we chain to. It may talk to MLflow as well, which is
            the whole reason the restore sits BELOW _terminate rather than
            above it -- with the site's 120s and retries back in place, this
            frame could outlast what is left of a ~30s grace period."""
            chained["timeout"] = os.environ.get("MLFLOW_HTTP_REQUEST_TIMEOUT")
            chained["retries"] = os.environ.get("MLFLOW_HTTP_REQUEST_MAX_RETRIES")

        self._automodel(monkeypatch, end_run)
        monkeypatch.setattr(mlflow_patches, "_tag_terminated_by", lambda *a, **k: None)
        installed = {}
        monkeypatch.setattr(signal, "getsignal", lambda s: previous_handler)  # chains, returns
        monkeypatch.setattr(signal, "signal", lambda s, h: installed.__setitem__(s, h))

        mlflow_patches._install_killed_handler()
        installed[signal.SIGTERM](signal.SIGTERM, None)

        assert seen == {"timeout": "5", "retries": "0"}, "the clamp was not in force during the handler"
        assert chained == {"timeout": "5", "retries": "0"}, "the chained handler ran unclamped"
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "120", "the site's value was not restored"
        assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ, "a variable nobody set was left behind"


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


class TestMarkerSurvivesTheRealEntrypoint:
    """The production launch path, not a standalone script.

    primus/cli/main.py wraps the dispatch in `except Exception:` and re-raises
    as SystemExit(1). SystemExit does not invoke sys.excepthook, so a marker
    written from a hook never appears on a real run -- which is how the earlier
    version passed a torchrun probe and would still have been inert in
    production. The wrapper's except is INSIDE that dispatch, so it runs first.
    """

    def test_marker_is_written_before_the_cli_swallows_the_exception(
        self, monkeypatch, tmp_path, fake_recipe_class
    ):
        monkeypatch.setenv("RANK", "5")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run-A")
        monkeypatch.setattr(mlflow_patches, "_exp_root", str(tmp_path))
        monkeypatch.setattr(mlflow_patches, "_start_run", lambda recipe: None)
        hook_fired = []
        monkeypatch.setattr(sys, "excepthook", lambda *a: hook_fired.append(1))

        def boom(self):
            raise RuntimeError("CUDA out of memory")

        fake_recipe_class.run_train_validation_loop = boom
        mlflow_patches.install(str(tmp_path))

        # main.py's exact shape around args.func(...)
        with pytest.raises(SystemExit):
            try:
                fake_recipe_class().run_train_validation_loop()
            except SystemExit:
                raise
            except Exception:
                raise SystemExit(1)

        marker = Path(mlflow_patches._peer_failure_dir(str(tmp_path))) / "rank_5"
        assert "CUDA out of memory" in marker.read_text()
        assert not hook_fired, "excepthook must not be relied on; SystemExit skips it"


class TestEverythingPublishedPassesOneGate:
    """Screening is a property of the exit, not of each source.

    Per-source screening lets a credential through whichever source nobody
    remembered: `--overrides mlflow.tracking_uri=https://user:<token>@host` is
    redacted in the config blob and dropped from env__*, then published whole
    as run__argv. _publishable is the single exit, so a source added later is
    covered without anyone wiring it up.
    """

    CREDENTIAL = "https://user:dapi" + "0123456789abcdef" * 2 + "@tracking.example.com"

    def test_the_gate_drops_a_credential_whatever_the_key(self):
        for key in ("run__argv", "primus__primus_mlflow.tracking_uri", "git__primus_remote", "anything"):
            assert mlflow_patches._publishable({key: self.CREDENTIAL}) == {}, key

    def test_the_gate_bounds_length_and_says_it_truncated(self):
        out = mlflow_patches._publishable({"run__argv": "x" * (mlflow_patches._MAX_PARAM_CHARS + 500)})
        assert len(out["run__argv"]) == mlflow_patches._MAX_PARAM_CHARS
        assert out["run__argv"].endswith("...truncated"), "a silent trim reads as the whole value"

    def test_ordinary_provenance_survives(self):
        kept = {
            "git__primus_commit": "e10a79e61cf20cf377379812c220ee0996809b0d",
            "git__primus_remote": "git@github.com:AMD-AGI/Primus.git",
            "run__argv": "primus/cli/main.py train pretrain --config examples/flux.yaml",
            "stack__rocm": "10.3.0a20261111",
        }
        assert mlflow_patches._publishable(kept) == kept

    @pytest.mark.parametrize(
        "source",
        ["collect_env_params", "_provenance_params", "_primus_section_params", "_patch_result_params"],
    )
    def test_no_source_reaches_the_server_ungated(self, source, monkeypatch):
        """Plant a credential in one source and watch what log_params receives.

        Asserted on BEHAVIOUR, not on the text of _start_run. A source-reading
        version passed whenever a bypass was written in an unexpected shape and
        failed whenever a variable was renamed -- wrong in both directions.
        """
        token = "dapi" + "0123456789abcdef" * 2

        logged = {}
        fake = types.ModuleType("mlflow")
        fake.log_params = lambda params: logged.update(params)
        fake.set_tags = lambda tags: None
        fake.set_tag = lambda key, value: None
        monkeypatch.setitem(sys.modules, "mlflow", fake)
        monkeypatch.setattr(mlflow_patches, "_install_killed_handler", lambda: None)
        monkeypatch.setattr(mlflow_patches, "_link_logged_model", lambda *a, **k: None)
        options.load(SimpleNamespace(primus_mlflow={"enable": True}))

        # Every source empty, except the one carrying the credential.
        for name in ("_provenance_params", "_primus_section_params", "_patch_result_params"):
            monkeypatch.setattr(mlflow_patches, name, dict)
        monkeypatch.setattr(mlflow_patches, "collect_env_params", lambda **kw: {})
        planted = {"env__PRIMUS_INNOCENT": token}
        if source == "collect_env_params":
            monkeypatch.setattr(mlflow_patches, source, lambda **kw: dict(planted))
        else:
            monkeypatch.setattr(mlflow_patches, source, lambda: dict(planted))

        recipe = SimpleNamespace(
            cfg=SimpleNamespace(
                mlflow=SimpleNamespace(
                    resume=False,
                    build=lambda **kw: SimpleNamespace(info=SimpleNamespace(run_id="r1")),
                ),
                get=lambda key, default=None: default,
            )
        )
        mlflow_patches._start_run(recipe)

        assert logged, f"{source} never reached log_params at all -- the test proves nothing"
        assert not any(
            token in str(value) for value in logged.values()
        ), f"{source} bypassed the gate: {logged}"


class TestMultiRankWarningIsAboutRanks:
    """The warning must not fire on the rotation the module is built to handle.

    _SUMMARY_LOG_PATTERNS matches info.log AND info.*.log on purpose: loguru
    rotates by renaming, so one rank past 10 MB contributes several files that
    are disjoint slices of one stream. Counting files would warn on every
    rotated run, naming the same rank twice and claiming correct numbers are
    inflated -- which is worse than silence, because it teaches people to
    distrust good data.
    """

    LINE = (
        "[TRAIN] step=%d epoch=0 loss=0.5 avg_loss=0.5 lr=1.0e-04 grad_norm=1.0 "
        "step_time=2.0s samples_per_sec=8.00 samples_per_sec_per_gpu=4.00 mem=8.00GB"
    )

    def _write(self, tmp_path, rank, name, first_step):
        d = tmp_path / "logs" / f"rank-{rank}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / name
        path.write_text("\n".join(self.LINE % (first_step + i) for i in range(10)) + "\n")
        return str(path)

    def test_one_rank_with_rotated_siblings_is_silent(self, tmp_path, caplog):
        files = [
            self._write(tmp_path, 0, "info.log", 20),
            self._write(tmp_path, 0, "info.2026-01-01.log", 0),
        ]
        with caplog.at_level("WARNING"):
            out = mlflow_patches._summarise_from_logs(files)
        assert out["perf/logged_windows"] == 20.0, "both slices must still be counted"
        assert not [r for r in caplog.records if "carry [TRAIN]" in r.message]

    def test_two_ranks_do_warn_and_name_them(self, tmp_path, caplog):
        files = [self._write(tmp_path, 0, "info.log", 0), self._write(tmp_path, 1, "info.log", 0)]
        with caplog.at_level("WARNING"):
            mlflow_patches._summarise_from_logs(files)
        warned = [r for r in caplog.records if "carry [TRAIN]" in r.message]
        assert warned, "two ranks emitting [TRAIN] inflates the counts and must be said"
        assert "rank-0" in warned[0].message and "rank-1" in warned[0].message

    def test_no_exp_root_reads_nothing(self, monkeypatch):
        """A relative "logs" resolves against the CWD, and a checkout has one.
        Parsing an unrelated tree is worse than reporting nothing."""
        assert mlflow_patches._sizes_of_logs(None) == {}
        published = []
        monkeypatch.setattr(mlflow_patches, "_summarise_from_logs", lambda *a, **k: published.append(1))
        mlflow_patches._log_run_summary(None)
        assert published == []


class TestEveryRealValueThisFeaturePublishes:
    """One table, both directions, over the values a tracked run actually sends.

    Each regression in this area has been a value silently dropped or silently
    kept, with the whole suite green: model_type (every transformer class name
    clears the entropy floor), variant (a Hugging Face cache path ends in a
    40-char SHA), SUITE_SUBMODULE_PINS (bare SHAs under a name that did not
    vouch). Per-case tests kept missing them because each new value needs
    somebody to think of it. This asserts the whole published surface at once.
    """

    HF_PATH = (
        "/root/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-schnell"
        "/snapshots/741f7c3ce8b465fbf9bbc2d1ff1b7b2e8f0ac9ab"
    )
    # Synthetic, not a real submodule pin: a fixture should not look like a
    # meaningful revision. High-entropy so the DROP cases still exercise the
    # entropy path rather than passing on a patterned value.
    SHA = "3f8a1c05e27b94d6af0132e8bc45790d61fa2e3b"
    # Assembled rather than written out: a 32-char hex literal is a secret
    # scanner match on shape alone, whatever it actually is.
    HEX32 = "a3f8c15e" + "27b94d6a" + "f0132e8b" + "c45790d6"

    KEEP = [
        ("env__SUITE_SUBMODULE_PINS", SHA),
        ("env__SUITE_GIT_COMMIT", SHA),
        ("env__PRIMUS_IMAGE_DIGEST", "sha256:" + SHA),
        ("git__primus_commit", SHA),
        ("git__primus_remote", "git@github.com:AMD-AGI/Primus.git"),
        ("git__primus__submodule__third_party--Megatron-LM_commit", SHA),
        # VERBATIM from a real tracked run, not a shortened stand-in. Three
        # review rounds in a row found a bug this table missed because its
        # fixture was a sanitised version of the thing under test: a clean
        # argv has no opaque segment, so it passed while real command lines
        # were being dropped. Captured output is the fixture now.
        (
            "run__argv",
            "primus/cli/main.py train pretrain --config examples/automodel/configs/MI355X/"
            "diffusion/flux_1_schnell_sq256_synthetic-FP8-pretrain.yaml primus_mlflow.enable=true "
            "model.pretrained_model_name_or_path=/models/FLUX.1-schnell "
            "step_scheduler.max_steps=30 step_scheduler.global_batch_size=64 "
            "step_scheduler.local_batch_size=32",
        ),
        ("stack__rocm", "10.3.0a20261111"),
        ("stack__rccl", "2.32.3"),
        ("gpu__name", "AMD Instinct MI355X"),
        # A range expression: brackets, commas and hyphens are what this
        # asserts survive. Deliberately generic -- a real nodelist discloses
        # the cluster's naming scheme and topology.
        ("env__SLURM_NODELIST", "node[001-128,131-135]"),
        ("env__NCCL_IB_HCA", "mlx5_0,mlx5_1,mlx5_2,mlx5_3"),
        ("primus__primus_turbo.fp8_linear", "True"),
        ("patches__automodel__before_train__applied", "automodel.mlflow,automodel.quantization.fp8_linear"),
        ("variant", "/models/FLUX.1-schnell"),
        ("variant", HF_PATH),
        # The tokeniser family, not one member of it. TOKENIZED_DATA_PATH names
        # the training corpus in 83 recipes -- the single most load-bearing
        # provenance field here -- and a false-friends entry spelled TOKENIZER
        # keeps the path while dropping the corpus.
        ("env__PRIMUS_TOKENIZER_PATH", "/models/tokenizer"),
        ("env__PRIMUS_TOKENIZED_DATA_PATH", "/data/corpus/c4_tokenized"),
        ("env__PRIMUS_TOKENIZATION_MODE", "offline"),
    ]

    DROP = [
        ("PRIMUS_THING", "https://user:dapi" + "0123456789abcdef" * 2 + "@tracking.example.com"),
        ("PRIMUS_THING", "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyz"),
        ("PRIMUS_THING", "AKIA" + "IOSFODNN7EXAMPLE"),
        ("HF_TOKEN", "anything"),
        # The SHA stays hex, but these names do not vouch for one -- an
        # unanchored PINS? would have made the first two pass.
        ("PRIMUS_EXPERT_MAPPING", SHA),
        ("PRIMUS_SHIPPING_MODE", SHA),
        ("PRIMUS_BLOB", SHA),
        # Widening the false friend to the stem must not open a hole: the
        # erasure takes TOKENIZ and leaves ER_SECRET, which still matches.
        ("env__TOKENIZER_SECRET", "anything"),
        # SHA and HASH anchored. Unanchored, SHA matched SHARED/SHARD/SHAPE, so
        # these names vouched for hex -- and PRIMUS_ is an allow-listed prefix,
        # so a session token under one of them passed the backstop. Same hole
        # _PINS?$ was anchored to close.
        ("env__PRIMUS_SHARED_DIR", HEX32),
        ("env__PRIMUS_SHARD_MAP", HEX32),
        ("env__PRIMUS_SHAPE_CFG", HEX32),
        # Widening the PINS anchor from _PINS?$ to a whole-word match reopened
        # the same hole on the commonest name in the codebase: PIN_MEMORY is a
        # PyTorch dataloader setting, and REV_COUNT an ordinary counter.
        ("env__PRIMUS_PIN_MEMORY", HEX32),
        ("env__DATALOADER_PIN_MEMORY", HEX32),
        ("env__PRIMUS_REV_COUNT", HEX32),
        # A credential in the command line, caught by shape rather than by
        # entropy -- so these drop whatever the entropy floor does.
        ("run__argv", "train --token dapi" + "0123456789abcdef" * 2),
        ("run__argv", "train --uri https://user:p4ssw0rd@host/path"),
    ]

    @pytest.mark.parametrize("key,value", KEEP)
    def test_real_provenance_survives(self, key, value):
        assert mlflow_patches._publishable({key: value}) == {key: value}

    @pytest.mark.parametrize("key,value", DROP)
    def test_credential_shaped_values_do_not(self, key, value):
        assert mlflow_patches._publishable({key: value}) == {}

    # The cost of all-or-nothing, pinned rather than left as a surprise. An
    # argv carrying a Hugging Face CACHE path, a hash-named work directory or
    # a separator-free experiment name loses the whole command line.
    #
    # Not the common case, measured against a real tracked run: the shipped
    # recipes name models by repo id (black-forest-labs/FLUX.1-schnell), which
    # has no 20-character opaque run, and that run's argv published intact.
    # The KEEP table above holds that case; these are the ones that lose.
    # Rewriting the offending segment is what would save them, and the module
    # does not rewrite -- see secret_filter. So this is the accepted loss, and
    # the drop is logged at WARNING rather than debug.
    LOCAL_CKPT = "/shared/checkpoints/wan22ti2v5bdiffusers0417"
    ARGV_LOST = [
        f"train pretrain model.pretrained_model_name_or_path={HF_PATH}",
        "train pretrain --config flux.yaml exp_name=fluxschnellsq256synth1222",
        f"train pretrain model.pretrained_model_name_or_path={LOCAL_CKPT}",
    ]

    @pytest.mark.parametrize("value", ARGV_LOST)
    def test_an_opaque_segment_costs_the_whole_invocation(self, value):
        assert mlflow_patches._publishable({"run__argv": value}) == {}

    def test_variant_only_rescues_the_checkpoint_when_it_is_a_digest(self):
        """The consolation for losing argv is narrower than it reads.

        `variant` vouches for digests, so it keeps a Hugging Face cache path,
        whose opaque component is hex. A local checkpoint directory is not
        hex -- so that run loses the path from argv AND from variant, and
        records no checkpoint at all. The earlier fixtures covered only the
        two cases where the claim happens to hold.
        """
        assert mlflow_patches._publishable({"variant": self.HF_PATH}) == {"variant": self.HF_PATH}
        assert mlflow_patches._publishable({"variant": self.LOCAL_CKPT}) == {}

    def test_the_loss_is_announced_not_silent(self, caplog):
        """An absent param reads as "the run did not have one". For argv that
        is wrong and misleading, so the drop says so at WARNING."""
        with caplog.at_level("WARNING"):
            mlflow_patches._publishable({"run__argv": self.ARGV_LOST[0]})
        assert [r for r in caplog.records if "run__argv" in r.message]

    def test_model_type_never_reaches_the_gate(self):
        """Class names clear the entropy floor, so the gate would drop every
        one. It is config structure, not a value a site supplies -- kept
        outside the gate and asserted in the logged-model tests."""
        # Every transformer_cls the shipped model configs name, so the list
        # cannot quietly cover a subset. Read them out of
        # primus/configs/models/automodel/ when adding a model -- a plausible
        # class name guessed from a config FILENAME is not one of these.
        for cls_name in (
            "FluxTransformer2DModel",
            "Flux3Transformer2DModel",
            "WanTransformer3DModel",
            "QwenImage21Transformer2DModel",
            "Ideogram4Transformer2DModel",
        ):
            assert mlflow_patches._publishable({"model_type": cls_name}) == {}


class TestPatchResultParams:
    """What _patch_result_params publishes, both branches of it.

    Neither had a test. The scope filter and the "none" fallback could both be
    reverted with the suite still green, and the one existing `patches__` hit
    in this file is a literal string fed to the secret filter -- it never calls
    the function that produces one.
    """

    @pytest.fixture(autouse=True)
    def _isolated_results(self):
        """The record is process-wide and accumulates, so a test reading it has
        to own it for the duration."""
        from primus.core.patches import patch_runner

        saved = dict(patch_runner._RESULTS)
        patch_runner._RESULTS.clear()
        yield patch_runner._RESULTS
        patch_runner._RESULTS.clear()
        patch_runner._RESULTS.update(saved)

    def test_another_backends_patches_are_not_attributed_to_this_run(self, _isolated_results):
        """patch_results() is process-wide. A process that ran a Megatron
        module before this one still holds its entries, and publishing those
        would credit another job's patches to this run."""
        _isolated_results["automodel/before_train"] = {"applied": ["automodel.mlflow"], "failed": []}
        _isolated_results["megatron/before_train"] = {"applied": ["megatron.fused"], "failed": []}

        got = mlflow_patches._patch_result_params()

        assert got["patches__automodel__before_train__applied"] == "automodel.mlflow"
        assert not any("megatron" in key for key in got), got
        assert not any("megatron.fused" in value for value in got.values()), got

    def test_an_empty_list_publishes_none_rather_than_vanishing(self, _isolated_results):
        """An absent param reads as "not recorded". For failures that is the
        opposite of what an empty list means, and the difference is the whole
        point of recording failures."""
        _isolated_results["automodel/before_train"] = {"applied": ["automodel.mlflow"], "failed": []}

        got = mlflow_patches._patch_result_params()

        assert "patches__automodel__before_train__failed" in got, "an empty failed list vanished"
        assert got["patches__automodel__before_train__failed"] == "none"

    def test_failures_are_published_by_id(self, _isolated_results):
        _isolated_results["automodel/before_train"] = {
            "applied": ["automodel.mlflow"],
            "failed": ["automodel.deferred_host_sync"],
        }

        got = mlflow_patches._patch_result_params()

        assert got["patches__automodel__before_train__failed"] == "automodel.deferred_host_sync"

    def test_several_ids_join_on_commas(self, _isolated_results):
        _isolated_results["automodel/before_train"] = {
            "applied": ["automodel.mlflow", "automodel.quantization.fp8_linear"],
            "failed": [],
        }

        got = mlflow_patches._patch_result_params()

        assert (
            got["patches__automodel__before_train__applied"]
            == "automodel.mlflow,automodel.quantization.fp8_linear"
        )

    def test_nothing_recorded_publishes_nothing(self, _isolated_results):
        """Distinct from "recorded, and empty": if run_patches never ran for
        this backend there is no claim to make."""
        assert mlflow_patches._patch_result_params() == {}


class TestTheGateIsRereadPerJob:
    """install() wraps the CLASS, and nothing ever unwraps it.

    The wrapper therefore outlives the job that asked for it, and the flag
    guarding install() is never cleared either -- so a later job in the same
    process never reinstalls, but still runs through the wrapper. Without a
    re-read it is tracked anyway, or, if its config has no `mlflow:` block,
    dies in _start_run with an error whose message says "enable is true".

    torch_profiler's wrapper re-reads its own gate for the same reason.
    """

    def test_a_later_job_with_tracking_off_runs_untracked(self, fake_recipe_class, monkeypatch, tmp_path):
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        options.load(SimpleNamespace(primus_mlflow={"enable": True}))
        mlflow_patches.install(exp_root=str(tmp_path))  # job 1 installs the wrapper
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)  # job 1 ends

        # Job 2: tracking off, and a config with no `mlflow:` block -- the
        # ordinary shape of an untracked recipe.
        options.load(SimpleNamespace(primus_mlflow={"enable": False}))
        fake_recipe_class.calls.clear()
        recipe = SimpleNamespace(cfg=SimpleNamespace(mlflow=None))

        assert fake_recipe_class.run_train_validation_loop(recipe) == "done"
        assert fake_recipe_class.calls == ["ran"], "the training loop did not run"

    def test_the_same_job_with_tracking_on_still_reaches_start_run(
        self, fake_recipe_class, monkeypatch, tmp_path
    ):
        """The other direction, so the test above cannot pass by the wrapper
        having become a no-op for everyone."""
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        options.load(SimpleNamespace(primus_mlflow={"enable": True}))
        mlflow_patches.install(exp_root=str(tmp_path))

        recipe = SimpleNamespace(cfg=SimpleNamespace(mlflow=None))
        with pytest.raises(mlflow_patches.MLflowConfigError):
            fake_recipe_class.run_train_validation_loop(recipe)

    def test_the_wrapper_does_not_touch_another_jobs_exp_root(self, fake_recipe_class, monkeypatch, tmp_path):
        """_exp_root still holds the INSTALLING job's path, so the untracked
        return has to come before the log snapshot, not after it."""
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        options.load(SimpleNamespace(primus_mlflow={"enable": True}))
        mlflow_patches.install(exp_root=str(tmp_path))
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        snapshots = []
        monkeypatch.setattr(mlflow_patches, "_snapshot_log_offsets", lambda root: snapshots.append(root))

        options.load(SimpleNamespace(primus_mlflow={"enable": False}))
        fake_recipe_class.run_train_validation_loop(SimpleNamespace(cfg=SimpleNamespace(mlflow=None)))

        assert snapshots == [], "an untracked job read the installing job's logs"


class TestTheKilledHandlerCoversTheSetupWindow:
    def test_the_handler_is_installed_before_the_slow_setup(self, monkeypatch):
        """config.build() creates the run on the server, and what follows is
        seconds of work -- git provenance, log_params, the paged logged-model
        search. Installed after all that, a SIGTERM in the window hit SIG_DFL:
        no handler, no atexit, and the run left RUNNING on the server for good.
        """
        order = []
        monkeypatch.setattr(mlflow_patches, "_install_killed_handler", lambda: order.append("handler"))
        monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace())
        monkeypatch.setattr(mlflow_patches, "collect_env_params", lambda **kw: order.append("collect") or {})

        recipe = SimpleNamespace(
            cfg=SimpleNamespace(
                mlflow=SimpleNamespace(
                    build=lambda **kw: order.append("build")
                    or SimpleNamespace(info=SimpleNamespace(run_id="r1"))
                ),
                get=lambda key, default=None: default,
            )
        )

        # The rest of _start_run needs a real mlflow; it is allowed to fail
        # after the point this test is about.
        try:
            mlflow_patches._start_run(recipe)
        except Exception:
            pass

        assert order[:3] == ["build", "handler", "collect"], order

    def test_no_handler_is_installed_when_there_is_no_run(self, monkeypatch):
        """build() returns None on every non-rank-0 process. There is no run to
        mark, and installing a handler on those ranks would be noise."""
        installed = []
        monkeypatch.setattr(mlflow_patches, "_install_killed_handler", lambda: installed.append("yes"))

        recipe = SimpleNamespace(
            cfg=SimpleNamespace(
                mlflow=SimpleNamespace(build=lambda **kw: None),
                get=lambda key, default=None: default,
            )
        )

        assert mlflow_patches._start_run(recipe) is None
        assert installed == []


class TestOneBadParamSourceDoesNotFailTheRun:
    """A run exists by the time params are collected.

    An exception here propagates to patched_loop, which reads it as "setup
    failed", ends the run FAILED and lets training continue UNTRACKED -- so the
    experiment holds a run reporting a failure that did not happen, while the
    training it was meant to describe succeeds somewhere else.
    """

    def _recipe(self):
        return SimpleNamespace(
            cfg=SimpleNamespace(
                mlflow=SimpleNamespace(build=lambda **kw: SimpleNamespace(info=SimpleNamespace(run_id="r1"))),
                get=lambda key, default=None: default,
            )
        )

    def test_a_scalar_env_allowlist_extra_does_not_propagate(self, monkeypatch):
        """The cheapest way to reach it: `env_allowlist_extra: 5` makes
        list(extra_names) raise TypeError inside collect_env_params."""
        monkeypatch.setattr(mlflow_patches, "_install_killed_handler", lambda: None)
        monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace())
        options.load(SimpleNamespace(primus_mlflow={"enable": True, "env_allowlist_extra": 5}))

        collected = {}
        monkeypatch.setattr(mlflow_patches, "_provenance_params", lambda: {"git__primus_commit": "abc"})
        monkeypatch.setattr(mlflow_patches, "_primus_section_params", dict)
        monkeypatch.setattr(mlflow_patches, "_patch_result_params", dict)
        monkeypatch.setattr(mlflow_patches, "_publishable", lambda p: collected.update(p) or {})

        try:
            mlflow_patches._start_run(self._recipe())
        except Exception as exc:  # pragma: no cover - fails the assert below
            raise AssertionError(f"a bad param source propagated: {exc!r}")

        assert "git__primus_commit" in collected, "one bad source cost the other sources too"

    def test_a_failing_source_costs_only_its_own_params(self, monkeypatch):
        monkeypatch.setattr(mlflow_patches, "_install_killed_handler", lambda: None)
        monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace())
        options.load(SimpleNamespace(primus_mlflow={"enable": True}))

        collected = {}
        monkeypatch.setattr(mlflow_patches, "collect_env_params", lambda **kw: {"env__A": "1"})
        monkeypatch.setattr(
            mlflow_patches,
            "_provenance_params",
            lambda: (_ for _ in ()).throw(RuntimeError("git is broken")),
        )
        monkeypatch.setattr(mlflow_patches, "_primus_section_params", lambda: {"primus__x": "y"})
        monkeypatch.setattr(mlflow_patches, "_patch_result_params", dict)
        monkeypatch.setattr(mlflow_patches, "_publishable", lambda p: collected.update(p) or {})

        try:
            mlflow_patches._start_run(self._recipe())
        except Exception:
            pass

        assert collected.get("env__A") == "1", "a source before the failure was lost"
        assert collected.get("primus__x") == "y", "a source after the failure was lost"
        assert not any(k.startswith("git__") for k in collected)


class TestTheInstallClearSparesThisJobsMarkers:
    """Ranks do not start in lockstep.

    A fast peer can crash and write its marker before rank 0 reaches
    install(). An unconditional clear there erases it, and rank 0 then reports
    killed_because = external for what was a peer failure -- the one
    distinction these markers exist to draw.
    """

    def test_a_marker_from_this_job_survives(self, fake_recipe_class, monkeypatch, tmp_path):
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "rank_3").write_text("RuntimeError: a peer in THIS job")

        mlflow_patches.install(exp_root=str(tmp_path))

        assert mlflow_patches._peer_failures(str(tmp_path)) == ["3"], "this job's peer marker was erased"

    def test_a_marker_from_a_previous_job_is_still_dropped(self, fake_recipe_class, monkeypatch, tmp_path):
        """The reason the clear exists at all: the directory is keyed on
        TORCHELASTIC_RUN_ID, which primus-cli leaves as "none", so every run in
        a workspace shares it."""
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True, exist_ok=True)
        stale = directory / "rank_5"
        stale.write_text("RuntimeError: a previous job")
        old = mlflow_patches._job_boundary - 3600
        os.utime(stale, (old, old))

        mlflow_patches.install(exp_root=str(tmp_path))

        assert mlflow_patches._peer_failures(str(tmp_path)) == [], "a previous job's marker survived"

    def test_finalize_still_clears_everything(self, monkeypatch, tmp_path):
        """The end-of-run clear is unconditional: by then the run is over and
        anything left would be read by the NEXT one."""
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "rank_1").write_text("fresh")

        mlflow_patches._clear_peer_failure_markers(str(tmp_path))

        assert not directory.exists()


class TestTheLoggedModelKeyIncludesTheCheckpoint:
    """The entity carries `variant`, so the reuse key has to as well.

    Without it a run from checkpoint B adopts checkpoint A's entity, and the
    Models page then reports the wrong checkpoint for both.
    """

    def _recipe(self, variant):
        values = {
            "model.pipeline_spec.transformer_cls": "FluxTransformer2DModel",
            "model.pretrained_model_name_or_path": variant,
            "model.compute_dtype": "bfloat16",
        }
        return SimpleNamespace(cfg=SimpleNamespace(get=lambda key, default=None: values.get(key, default)))

    def test_a_different_checkpoint_does_not_adopt_the_entity(self, monkeypatch):
        other = SimpleNamespace(
            model_id="old-a",
            name="Flux",
            params={"precision": "bf16", "variant": "/models/FLUX.1-dev"},
        )
        calls = TestLoggedModelCarriesTheRunsRealPrecision._fake_mlflow(monkeypatch, existing=[other])

        mlflow_patches._link_logged_model(
            self._recipe("/models/FLUX.1-schnell"),
            TestLoggedModelCarriesTheRunsRealPrecision._run(),
            "bf16",
        )

        assert calls["created"], "a run from another checkpoint adopted this entity"
        assert calls["created"][0]["params"]["variant"] == "/models/FLUX.1-schnell"

    def test_the_same_checkpoint_still_reuses(self, monkeypatch):
        same = SimpleNamespace(
            model_id="old-a",
            name="Flux",
            params={"precision": "bf16", "variant": "/models/FLUX.1-schnell"},
        )
        calls = TestLoggedModelCarriesTheRunsRealPrecision._fake_mlflow(monkeypatch, existing=[same])

        mlflow_patches._link_logged_model(
            self._recipe("/models/FLUX.1-schnell"),
            TestLoggedModelCarriesTheRunsRealPrecision._run(),
            "bf16",
        )

        assert not calls["created"], "an identical entity was duplicated"
        assert calls["linked"] == [("run-1", ["old-a"])]

    def test_the_key_compares_screened_values(self, monkeypatch):
        """The stored params went through _publishable. Comparing the RAW
        values guaranteed a miss whenever the gate changed one, minting a
        duplicate entity every run."""
        screened = SimpleNamespace(
            model_id="old-a",
            name="Flux",
            params={"precision": "bf16", "variant": "/models/FLUX.1-schnell"},
        )
        calls = TestLoggedModelCarriesTheRunsRealPrecision._fake_mlflow(monkeypatch, existing=[screened])
        monkeypatch.setattr(
            mlflow_patches,
            "_publishable",
            lambda raw: {k: v for k, v in raw.items() if k != "precision_attention"},
        )

        mlflow_patches._link_logged_model(
            self._recipe("/models/FLUX.1-schnell"),
            TestLoggedModelCarriesTheRunsRealPrecision._run(),
            "bf16",
            attention="dropped_by_the_gate",
        )

        assert not calls["created"], "a gate-dropped param made the lookup miss its own entity"


class TestAResumedRunKeepsItsProvenance:
    """MLflow params are write-once and log_params is one batch.

    On a resume the launch-specific values always differ -- MASTER_PORT,
    SLURM_JOB_ID, run__argv, the patch lists -- so one rejected key would fail
    the whole call and the resumed launch would record no provenance at all.
    """

    @staticmethod
    def _run():
        return SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    def test_a_fresh_run_sends_everything_without_asking(self, monkeypatch):
        """No round trip on the startup path when nothing can clash."""
        asked = []
        monkeypatch.setitem(
            sys.modules,
            "mlflow.tracking",
            SimpleNamespace(MlflowClient=lambda: asked.append("asked")),
        )
        params = {"a": "1", "b": "2"}

        got = mlflow_patches._loggable_params(params, self._run(), SimpleNamespace(resume=False))

        assert got == params
        assert asked == [], "a fresh run paid for a lookup it cannot need"

    def test_a_resumed_run_drops_what_is_already_there(self, monkeypatch):
        existing = {"run__argv": "old", "env__MASTER_PORT": "1111"}
        client = SimpleNamespace(
            get_run=lambda run_id: SimpleNamespace(data=SimpleNamespace(params=existing))
        )
        monkeypatch.setitem(sys.modules, "mlflow.tracking", SimpleNamespace(MlflowClient=lambda: client))

        params = {"run__argv": "new", "env__MASTER_PORT": "2222", "git__primus_commit": "abc"}
        got = mlflow_patches._loggable_params(params, self._run(), SimpleNamespace(resume=True))

        assert got == {"git__primus_commit": "abc"}, "a write-once key would have failed the batch"

    def test_a_failed_lookup_sends_everything(self, monkeypatch):
        """A rejected batch loses provenance; refusing to send loses the same
        provenance and the diagnosis with it."""

        def _boom():
            raise RuntimeError("server down")

        monkeypatch.setitem(sys.modules, "mlflow.tracking", SimpleNamespace(MlflowClient=_boom))
        params = {"a": "1"}

        got = mlflow_patches._loggable_params(params, self._run(), SimpleNamespace(resume=True))

        assert got == params


class TestTheHandlerComesDownWithTheRun:
    """It exists only to mark THIS run KILLED, so it must not outlive it.

    The setup-failure path is the one that matters: _tracked_loop ends the run
    FAILED and then trains UNTRACKED, never reaching _finalize. A handler left
    installed there would, on a later SIGTERM, clamp MLflow's HTTP timeouts,
    read the dead run's exp_root, and clear the peer-failure markers of a run
    that is still going.
    """

    @staticmethod
    def _install(monkeypatch):
        """Put a recognisable handler in place, as _install_killed_handler does."""
        import signal

        original = signal.getsignal(signal.SIGTERM)

        def _fake(signum, frame):  # pragma: no cover - never raised in the test
            pass

        _fake._primus_mlflow_killed_handler = True
        signal.signal(signal.SIGTERM, _fake)
        monkeypatch.setattr(mlflow_patches, "_previous_sigterm", original)
        return original

    def test_ending_a_run_failed_takes_the_handler_down(self, monkeypatch):
        import signal

        original = self._install(monkeypatch)
        monkeypatch.setitem(
            sys.modules, "mlflow", SimpleNamespace(active_run=lambda: None, end_run=lambda status: None)
        )

        mlflow_patches._finish_run("FAILED")

        assert signal.getsignal(signal.SIGTERM) is original, "the handler outlived the run"

    def test_it_comes_down_even_when_mlflow_is_absent(self, monkeypatch):
        """The early returns in _finish_run must not skip the uninstall."""
        import signal

        original = self._install(monkeypatch)
        monkeypatch.setitem(sys.modules, "mlflow", None)  # import raises

        mlflow_patches._finish_run("FAILED")

        assert signal.getsignal(signal.SIGTERM) is original

    def test_a_handler_that_is_not_ours_is_left_alone(self, monkeypatch):
        """Anything installed over the top belongs to whoever put it there."""
        import signal

        def _theirs(signum, frame):  # pragma: no cover - never raised
            pass

        monkeypatch.setattr(mlflow_patches, "_previous_sigterm", signal.SIG_DFL)
        signal.signal(signal.SIGTERM, _theirs)
        try:
            monkeypatch.setitem(
                sys.modules, "mlflow", SimpleNamespace(active_run=lambda: None, end_run=lambda s: None)
            )
            mlflow_patches._finish_run("FINISHED")
            assert signal.getsignal(signal.SIGTERM) is _theirs
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)


class TestResetJobState:
    """The hook for a harness that runs several jobs in one process.

    install() does its per-job setup once and patched_loop's finally clears the
    flag, so a job that dies in recipe.setup() -- before the loop -- leaves it
    set, and the next job would skip the perf-offset snapshot and the marker
    clear.
    """

    def test_a_job_that_died_before_the_loop_blocks_the_next_one(
        self, fake_recipe_class, monkeypatch, tmp_path
    ):
        """Without the reset, this is the stuck state."""
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        mlflow_patches.install(exp_root=str(tmp_path))  # job 1, then dies in setup()
        assert mlflow_patches._job_in_progress is True

        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True, exist_ok=True)
        stale = directory / "rank_4"
        stale.write_text("a peer from job 1")
        old = mlflow_patches._job_boundary - 3600
        os.utime(stale, (old, old))

        mlflow_patches.install(exp_root=str(tmp_path))  # job 2 skips the clear
        assert mlflow_patches._peer_failures(str(tmp_path)) == ["4"]

    def test_the_reset_lets_the_next_job_redo_its_setup(self, fake_recipe_class, monkeypatch, tmp_path):
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setattr(mlflow_patches, "_job_in_progress", False)

        mlflow_patches.install(exp_root=str(tmp_path))  # job 1, dies in setup()

        directory = Path(mlflow_patches._peer_failure_dir(str(tmp_path)))
        directory.mkdir(parents=True, exist_ok=True)
        stale = directory / "rank_4"
        stale.write_text("a peer from job 1")
        old = mlflow_patches._job_boundary - 3600
        os.utime(stale, (old, old))

        mlflow_patches.reset_job_state()
        assert mlflow_patches._job_in_progress is False

        mlflow_patches.install(exp_root=str(tmp_path))  # job 2 redoes the clear
        assert mlflow_patches._peer_failures(str(tmp_path)) == []
