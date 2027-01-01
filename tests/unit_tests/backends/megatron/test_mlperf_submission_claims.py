###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
What a Flux MLPerf log claims about the submission and how the run was set up.

A run of a benchmark with a compliance ruleset (``flux1``) states who submitted it, at what precision
it ran and how it was started, and the checker judges those statements. They come from config keys
with no defaults, and the run refuses to start on every rank while one is missing. Other benchmark
names keep the identity they have always logged and emit none of the new disclosure keys.

The logger runs against a recording stand-in for ``mlperf_logging.mllog``;
``test_mlperf_log_is_checker_valid.py`` hands a log written through the real one to the real checker.
"""

import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches import mlperf_logging_patches as patches
from tests.unit_tests.backends.megatron.mlperf_recording import install_recording_mllog
from tests.unit_tests.backends.megatron.test_mlperf_patches import (
    _install_fake_megatron,
    _make_ctx,
)

CLAIMS = dict(
    mlperf_submission_org="AMD",
    mlperf_submission_division="closed",
    mlperf_submission_platform="MI355X",
    mlperf_submission_status="onprem",
    mlperf_cache_cleared=True,
    mlperf_config_filename="config_8x8x32.sh",
    mlperf_lowest_numerical_precision_in_linear="fp8",
    mlperf_lowest_numerical_precision_in_attn="bfloat16",
    mlperf_lowest_numerical_precision_in_comm="bfloat16",
    mlperf_output_file=os.devnull,
)

# The switches of the shipped local-spec recipe, which the precision claims above are checked against: fp8
# linear layers, bfloat16 attention (no fp8 attention switch) and bfloat16 communication (no fp8 parameter
# gather).
SWITCHES = dict(
    transformer_impl="local",
    fp8="hybrid",
    fp4=None,
    fp4_recipe="nvfp4",
    fp8_param_gather=False,
    fp4_param_gather=False,
    fp8_dot_product_attention=False,
    fp8_multi_head_attention=False,
    use_turbo_attention=True,
    enable_turbo_attention_float8=False,
)
LINEAR = "mlperf_lowest_numerical_precision_in_linear"
ATTN = "mlperf_lowest_numerical_precision_in_attn"
COMM = "mlperf_lowest_numerical_precision_in_comm"


@pytest.fixture(autouse=True)
def _no_launcher_variables(monkeypatch):
    """Other benchmarks' logger reads these variables; a shell that exports them must not change a test."""
    for name in (
        "MLLOG_OUTPUT_FILE",
        "MLLOG_SUBMISSION_ORG",
        "MLLOG_SUBMISSION_DIVISION",
        "MLLOG_SUBMISSION_PLATFORM",
        "RANK",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def mllog(monkeypatch):
    recorder = install_recording_mllog(monkeypatch)
    monkeypatch.setattr(patches, "log_rank_0", lambda *a, **k: None)
    return recorder


def _args(**overrides):
    values = dict(
        mlperf_benchmark="flux1",
        global_batch_size=512,
        micro_batch_size=32,
        data_parallel_size=8,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        eval_interval=512,
        lr_warmup_iters=1600,
        clip_grad=1.0,
        **CLAIMS,
        **SWITCHES,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _logger(args, benchmark="flux1"):
    claims = patches.resolve_submission_claims(args, benchmark)
    return patches.FluxMLPerfLogger(
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        benchmark=benchmark,
        claims=claims,
    )


# ---------------------------------------------------------------------------
# resolve_submission_claims
# ---------------------------------------------------------------------------

REQUIRED_KEYS = [
    "mlperf_submission_org",
    "mlperf_submission_division",
    "mlperf_submission_platform",
    "mlperf_submission_status",
    "mlperf_cache_cleared",
    "mlperf_config_filename",
    "mlperf_lowest_numerical_precision_in_linear",
    "mlperf_lowest_numerical_precision_in_attn",
    "mlperf_lowest_numerical_precision_in_comm",
    "mlperf_output_file",
]


MODULE_CONFIG = (
    Path(__file__).resolve().parents[4] / "primus/configs/modules/megatron/primus_megatron_module.yaml"
)


class TestResolveSubmissionClaims:
    def test_a_complete_flux_config_resolves(self):
        claims = patches.resolve_submission_claims(_args(), "flux1")

        assert (claims.org, claims.division, claims.platform, claims.status) == (
            "AMD",
            "closed",
            "MI355X",
            "onprem",
        )
        assert claims.cache_cleared is True and claims.config_filename == "config_8x8x32.sh"
        assert claims.precisions == {
            "lowest_numerical_precision_in_linear": "fp8",
            "lowest_numerical_precision_in_attn": "bfloat16",
            "lowest_numerical_precision_in_comm": "bfloat16",
        }

    @pytest.mark.parametrize("key", REQUIRED_KEYS)
    @pytest.mark.parametrize("unset", [None, "", "   "])
    def test_every_claim_is_required(self, key, unset):
        with pytest.raises(RuntimeError, match=key):
            patches.resolve_submission_claims(_args(**{key: unset}), "flux1")

    def test_a_key_the_namespace_lacks_counts_as_missing(self):
        args = _args()
        del args.mlperf_submission_org

        with pytest.raises(RuntimeError, match="mlperf_submission_org"):
            patches.resolve_submission_claims(args, "flux1")

    def test_one_refusal_names_everything_missing(self):
        args = SimpleNamespace(mlperf_benchmark="flux1")

        with pytest.raises(RuntimeError) as refusal:
            patches.resolve_submission_claims(args, "flux1")

        for key in REQUIRED_KEYS:
            assert key in str(refusal.value)

    def test_no_claim_has_a_default_even_the_old_identity(self):
        """The values the logger used to fall back to are not accepted when absent."""
        args = _args(mlperf_submission_org=None, mlperf_submission_division=None)

        with pytest.raises(RuntimeError, match="mlperf_submission_org, .*mlperf_submission_division"):
            patches.resolve_submission_claims(args, "flux1")

    @pytest.mark.parametrize(
        "key, value",
        [
            ("mlperf_submission_division", "network"),
            ("mlperf_submission_status", "lab"),
            ("mlperf_cache_cleared", "maybe"),
            ("mlperf_lowest_numerical_precision_in_linear", "MXFP6"),
            ("mlperf_lowest_numerical_precision_in_attn", "bf16"),
            ("mlperf_lowest_numerical_precision_in_comm", "fp6"),
        ],
    )
    def test_a_value_the_checker_would_reject_is_refused_at_startup(self, key, value):
        with pytest.raises(RuntimeError, match=f"invalid: .*{key}={value!r}"):
            patches.resolve_submission_claims(_args(**{key: value}), "flux1")

    def test_the_open_division_is_refused_and_says_why(self):
        """The open Flux ruleset needs a record the logger does not write, so the log could not pass."""
        with pytest.raises(
            RuntimeError,
            match=r"invalid: .*mlperf_submission_division='open' \(closed only: .*averaged_validation_loss",
        ):
            patches.resolve_submission_claims(_args(mlperf_submission_division="open"), "flux1")

    @pytest.mark.parametrize(
        "value, expected", [(True, True), (False, False), ("true", True), ("False", False)]
    )
    def test_cache_cleared_is_a_boolean(self, value, expected):
        assert (
            patches.resolve_submission_claims(_args(mlperf_cache_cleared=value), "flux1").cache_cleared
            is expected
        )

    def test_no_claim_key_has_a_default_in_the_module_config(self):
        """A recipe that leaves a claim out gets null from the module config, and null is refused."""
        import yaml

        defaults = yaml.safe_load(MODULE_CONFIG.read_text())

        for key in REQUIRED_KEYS:
            assert key in defaults and defaults[key] is None, key

    @pytest.mark.parametrize("status", ["onprem", "cloud", "research"])
    def test_the_status_is_logged_as_stated(self, status):
        claims = patches.resolve_submission_claims(_args(mlperf_submission_status=status), "flux1")

        assert claims.status == status

    def test_the_status_has_no_default(self):
        """It used to be onprem when the config left it out; no ruleset check reads it, so nothing caught it."""
        args = _args()
        del args.mlperf_submission_status

        with pytest.raises(RuntimeError, match="missing: mlperf_submission_status"):
            patches.resolve_submission_claims(args, "flux1")

    def test_the_output_file_is_the_key(self, monkeypatch):
        monkeypatch.setenv("MLLOG_OUTPUT_FILE", "/results/from_env.out")

        claims = patches.resolve_submission_claims(_args(mlperf_output_file="/results/from_key.out"), "flux1")

        assert claims.output_file == "/results/from_key.out"

    def test_the_code_does_not_fill_the_output_file_from_the_variable(self, monkeypatch):
        """The recipes map MLLOG_OUTPUT_FILE onto the key; the code reads the key only."""
        monkeypatch.setenv("MLLOG_OUTPUT_FILE", "/results/mlperf_logging.out")

        with pytest.raises(RuntimeError, match="missing: .*mlperf_output_file"):
            patches.resolve_submission_claims(_args(mlperf_output_file=None), "flux1")

    @pytest.mark.parametrize(
        "key, unset", [("eval_interval", None), ("eval_interval", 0), ("clip_grad", None)]
    )
    def test_a_training_key_the_log_reads_is_required(self, key, unset):
        with pytest.raises(RuntimeError, match=f"missing: .*{key}"):
            patches.resolve_submission_claims(_args(**{key: unset}), "flux1")

    @pytest.mark.parametrize(
        "over",
        [dict(lr_warmup_fraction=0.3), dict(lr_warmup_samples=819200)],
        ids=["fraction", "samples"],
    )
    def test_a_warmup_the_log_cannot_state_in_steps_is_refused(self, over):
        with pytest.raises(RuntimeError, match=r"invalid: lr_warmup_fraction / lr_warmup_samples"):
            patches.resolve_submission_claims(_args(**over), "flux1")

    @pytest.mark.parametrize("over", [dict(), dict(lr_warmup_fraction=0.0, lr_warmup_samples=0)])
    def test_a_warmup_in_steps_or_none_is_accepted(self, over):
        patches.resolve_submission_claims(_args(lr_warmup_iters=1600, **over), "flux1")

    @pytest.mark.parametrize("benchmark", ["muse_spark_open", "image_qa"])
    def test_a_benchmark_without_a_ruleset_is_left_alone(self, benchmark):
        assert patches.resolve_submission_claims(SimpleNamespace(), benchmark) is None


# ---------------------------------------------------------------------------
# The precision values against the installed ruleset
# ---------------------------------------------------------------------------


def test_both_precision_lists_are_the_enum_of_the_installed_ruleset():
    """The Megatron logger and the diffusion logger each keep a copy of what the ruleset accepts.

    The two backends do not import each other (importing the diffusion one registers its adapter), so
    this is what keeps the copies from drifting apart or away from the ruleset the checker applies.
    """
    import ast

    import yaml

    from primus.backends.diffusion.patches.flux_mlperf_v61_logging import (
        ALLOWED_NUMERICAL_PRECISIONS,
    )

    mlperf_logging = pytest.importorskip("mlperf_logging")
    common = Path(mlperf_logging.__file__).parent / "compliance_checker/training_6.1.0/common.yaml"
    if not common.exists():
        pytest.skip("installed mlperf_logging has no training_6.1.0 ruleset")

    enums = {}
    for rule in yaml.safe_load(common.read_text()):
        key = rule.get("KEY") or {}
        if str(key.get("NAME", "")).startswith("lowest_numerical_precision_in_"):
            allowed = key["CHECK"].split(" in ", 1)[1]  # the CHECK is " v['value'] in ['fp64', 'fp32', ...] "
            enums[key["NAME"]] = frozenset(ast.literal_eval(allowed.strip()))

    assert set(enums) == set(patches._PRECISION_KEYS)
    for name, values in enums.items():
        assert patches._PRECISION_VALUES == values, name
        assert ALLOWED_NUMERICAL_PRECISIONS == values, name
    assert patches._WIDE_PRECISIONS < patches._PRECISION_VALUES


# ---------------------------------------------------------------------------
# The precision claims against the switches of the same config
# ---------------------------------------------------------------------------

TURBO_ATTENTION_SWITCH = "enable_turbo_attention_float8 \\(local spec or use_turbo_attention\\)"
TE_SPEC = dict(transformer_impl="transformer_engine")
LOCAL_RUNS_MXFP4 = "the local spec runs mxfp4"


class TestPrecisionClaimsAgainstSwitches:
    """A derived recipe that changes a switch must not keep claiming what the original ran at."""

    def test_the_shipped_combination_is_accepted(self):
        claims = patches.resolve_submission_claims(_args(), "flux1")

        assert list(claims.precisions.values()) == ["fp8", "bfloat16", "bfloat16"]

    @pytest.mark.parametrize(
        "over, expected",
        [
            pytest.param(dict(fp8=None), f"{LINEAR}='fp8' but none of fp8, fp4 is on", id="fp8-unset"),
            pytest.param(
                dict(enable_turbo_attention_float8=True),
                f"{ATTN}='bfloat16' but {TURBO_ATTENTION_SWITCH} is on \\(a switch that selects fp8 attention\\)",
                id="turbo-attention-fp8",
            ),
            pytest.param(
                dict(use_turbo_attention=False, enable_turbo_attention_float8=True),
                f"{ATTN}='bfloat16' but {TURBO_ATTENTION_SWITCH} is on",
                id="local-spec-runs-fp8-attention-without-use-turbo-attention",
            ),
            pytest.param(
                dict(enable_turbo_attention_float8=True, **TE_SPEC),
                f"{ATTN}='bfloat16' but {TURBO_ATTENTION_SWITCH} is on",
                id="te-spec-turbo-attention-fp8",
            ),
            pytest.param(
                dict(
                    use_turbo_attention=False, enable_turbo_attention_float8=True, **TE_SPEC, **{ATTN: "fp8"}
                ),
                f"{ATTN}='fp8' but none of fp8_dot_product_attention, fp8_multi_head_attention, "
                f"{TURBO_ATTENTION_SWITCH} is on",
                id="te-spec-turbo-flag-without-use-turbo-attention-is-not-fp8",
            ),
            pytest.param(
                dict(fp8_dot_product_attention=True),
                f"{ATTN}='bfloat16' but fp8_dot_product_attention is on",
                id="fp8-dot-product-attention",
            ),
            pytest.param(
                dict(fp8_multi_head_attention=True),
                f"{ATTN}='bfloat16' but fp8_multi_head_attention is on",
                id="fp8-multi-head-attention",
            ),
            pytest.param(
                dict(fp8_param_gather=True),
                f"{COMM}='bfloat16' but fp8_param_gather \\(with fp8\\) is on",
                id="fp8-param-gather",
            ),
            pytest.param(
                {LINEAR: "bfloat16"}, f"{LINEAR}='bfloat16' but fp8 is on", id="wide-linear-claim-with-fp8"
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="custom", **{LINEAR: "bfloat16"}),
                f"{LINEAR}='bfloat16' but fp4 is on",
                id="wide-linear-claim-with-fp4-whatever-the-recipe",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="mxfp4"),
                f"{LINEAR}='fp8' but fp4 is on and {LOCAL_RUNS_MXFP4}",
                id="fp4-instead-of-fp8",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="mxfp4", **{LINEAR: "bfloat16"}),
                f"{LINEAR}='bfloat16' but fp4 is on",
                id="wide-linear-claim-with-fp4",
            ),
            pytest.param(
                dict(fp4="e2m1", fp4_recipe="mxfp4", fp4_param_gather=True, **{LINEAR: "mxfp4"}),
                f"{COMM}='bfloat16' but fp4_param_gather \\(with fp4\\) is on",
                id="fp4-param-gather",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="mxfp4", **{LINEAR: "nvfp4"}),
                f"{LINEAR}='nvfp4' but fp4 is on and {LOCAL_RUNS_MXFP4}",
                id="fp4-claim-names-the-other-format",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="nvfp4", **{LINEAR: "nvfp4"}),
                f"{LINEAR}='nvfp4' but fp4 is on and {LOCAL_RUNS_MXFP4}",
                id="local-spec-runs-mxfp4-whatever-fp4-recipe-says",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="custom"),
                f"{LINEAR}='fp8' but fp4 is on and {LOCAL_RUNS_MXFP4}",
                id="local-spec-runs-mxfp4-with-a-custom-recipe",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_param_gather=True, **{LINEAR: "mxfp4", COMM: "nvfp4"}),
                f"{COMM}='nvfp4' but fp4_param_gather \\(with fp4\\) is on and {LOCAL_RUNS_MXFP4}",
                id="local-spec-gathers-mxfp4",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="nvfp4", **TE_SPEC, **{LINEAR: "mxfp4"}),
                f"{LINEAR}='mxfp4' but fp4 is on with fp4_recipe='nvfp4'",
                id="te-spec-runs-the-fp4-recipe-format",
            ),
            pytest.param(
                {ATTN: "fp8"},
                f"{ATTN}='fp8' but none of fp8_dot_product_attention, fp8_multi_head_attention, "
                f"{TURBO_ATTENTION_SWITCH} is on",
                id="fp8-attention-claim-without-a-switch",
            ),
            pytest.param(
                {COMM: "fp8"},
                f"{COMM}='fp8' but none of fp8_param_gather \\(with fp8\\), "
                "fp4_param_gather \\(with fp4\\) is on",
                id="fp8-comm-claim-without-a-gather",
            ),
        ],
    )
    def test_a_claim_a_switch_contradicts_is_refused(self, over, expected):
        with pytest.raises(RuntimeError, match=f"invalid: .*{expected}"):
            patches.resolve_submission_claims(_args(**over), "flux1")

    @pytest.mark.parametrize("wide", ["fp64", "fp32", "tf32", "fp16", "bfloat16", "Graphcore FLOAT 16.16"])
    @pytest.mark.parametrize(
        "over, key",
        [
            pytest.param({}, LINEAR, id="linear-fp8"),
            pytest.param(dict(enable_turbo_attention_float8=True), ATTN, id="attention-turbo-fp8"),
            pytest.param(dict(fp8_param_gather=True), COMM, id="communication-fp8-gather"),
        ],
    )
    def test_every_value_of_16_bits_or_wider_is_refused_while_a_switch_is_on(self, wide, over, key):
        with pytest.raises(RuntimeError, match=f"invalid: .*{re.escape(f'{key}={wide!r} but')}.* is on"):
            patches.resolve_submission_claims(_args(**over, **{key: wide}), "flux1")

    @pytest.mark.parametrize(
        "over",
        [
            pytest.param(
                dict(fp8_dot_product_attention=True, **TE_SPEC, **{ATTN: "fp8"}), id="fp8-attention"
            ),
            pytest.param(
                dict(fp8_multi_head_attention=True, **TE_SPEC, **{ATTN: "fp8"}), id="fp8-multi-head-attention"
            ),
            pytest.param(dict(enable_turbo_attention_float8=True, **{ATTN: "fp8"}), id="turbo-attention-fp8"),
            pytest.param(dict(fp8_param_gather=True, **{COMM: "fp8"}), id="fp8-param-gather"),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="mxfp4", **{LINEAR: "mxfp4"}), id="fp4-and-its-format"
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="nvfp4", **{LINEAR: "mxfp4"}),
                id="local-spec-runs-mxfp4-whatever-fp4-recipe-says",
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_param_gather=True, **{LINEAR: "mxfp4", COMM: "mxfp4"}),
                id="local-spec-gathers-mxfp4",
            ),
            pytest.param(
                dict(
                    fp8=None,
                    fp4="e2m1",
                    fp4_recipe="nvfp4",
                    fp4_param_gather=True,
                    **TE_SPEC,
                    **{LINEAR: "nvfp4", COMM: "nvfp4"},
                ),
                id="te-spec-fp4-parameter-gather",
            ),
            pytest.param(
                dict(use_turbo_attention=False, enable_turbo_attention_float8=True, **{ATTN: "fp8"}),
                id="local-spec-runs-fp8-attention-without-use-turbo-attention",
            ),
            pytest.param(
                dict(enable_turbo_attention_float8=True, **TE_SPEC, **{ATTN: "fp8"}),
                id="te-spec-turbo-attention-fp8",
            ),
            pytest.param(
                dict(use_turbo_attention=False, enable_turbo_attention_float8=True, **TE_SPEC),
                id="te-spec-turbo-flag-does-nothing-without-use-turbo-attention",
            ),
            pytest.param(
                dict(fp8=None, fp8_param_gather=True, **{LINEAR: "fp32"}),
                id="fp8-gather-does-nothing-without-fp8",
            ),
            pytest.param(
                dict(fp8=None, **{LINEAR: "fp32", COMM: "fp32", ATTN: "fp16"}),
                id="any-wide-value-without-a-switch",
            ),
            pytest.param({LINEAR: "mxfp6", "fp8": None}, id="a-claim-no-listed-switch-backs"),
            pytest.param({LINEAR: "int8", ATTN: "mxfp4"}, id="claims-no-listed-switch-backs"),
            pytest.param({LINEAR: "mxfp6"}, id="a-narrow-claim-is-not-a-wide-one"),
            pytest.param(
                {LINEAR: "mxfp4", COMM: "mxfp4", "fp8": None},
                id="mxfp4-reached-through-a-switch-the-table-does-not-know",
            ),
            pytest.param(
                {LINEAR: "nvfp4", COMM: "nvfp4", "fp8": None}, id="nvfp4-without-a-listed-fp4-switch"
            ),
            pytest.param(
                dict(fp8=None, fp4="e2m1", fp4_recipe="custom", **TE_SPEC, **{LINEAR: "mxfp4"}),
                id="te-spec-fp4-recipe-outside-the-allowed-set-is-not-compared",
            ),
        ],
    )
    def test_a_claim_its_switches_back_or_do_not_decide_is_accepted(self, over):
        claims = patches.resolve_submission_claims(_args(**over), "flux1")

        for key, value in over.items():
            if key.startswith("mlperf_lowest_numerical_precision_in_"):
                assert claims.precisions[key.removeprefix("mlperf_")] == value

    def test_the_refusal_names_every_contradiction_with_what_is_missing(self):
        args = _args(fp8=None, enable_turbo_attention_float8=True, mlperf_submission_org=None)

        with pytest.raises(RuntimeError) as refusal:
            patches.resolve_submission_claims(args, "flux1")

        message = str(refusal.value)
        assert "missing: mlperf_submission_org" in message
        assert f"{LINEAR}='fp8' but none of fp8, fp4 is on" in message
        assert (
            f"{ATTN}='bfloat16' but enable_turbo_attention_float8 (local spec or use_turbo_attention) is on"
            in message
        )

    def test_a_value_outside_the_allowed_set_is_reported_once(self):
        with pytest.raises(RuntimeError) as refusal:
            patches.resolve_submission_claims(_args(fp8=None, **{LINEAR: "FP8"}), "flux1")

        assert "but none of" not in str(refusal.value)
        assert f"{LINEAR}='FP8'" in str(refusal.value)

    def test_a_benchmark_without_a_ruleset_is_not_checked(self):
        assert patches.resolve_submission_claims(_args(fp8=None), "image_qa") is None


# ---------------------------------------------------------------------------
# The shipped recipes, through the config loader
# ---------------------------------------------------------------------------

RECIPE_DIR = Path(__file__).resolve().parents[4] / "examples/megatron/configs/MI355X/diffusion"
RECIPES = sorted(RECIPE_DIR.glob("flux_*_mlperf.yaml"))
# the variables a launch exports (README) -> the config key each one reaches in the recipes
LAUNCH = {
    "MLLOG_SUBMISSION_ORG": ("AMD", "mlperf_submission_org"),
    "MLLOG_SUBMISSION_DIVISION": ("closed", "mlperf_submission_division"),
    "MLLOG_SUBMISSION_PLATFORM": ("MI355X", "mlperf_submission_platform"),
    "MLLOG_SUBMISSION_STATUS": ("onprem", "mlperf_submission_status"),
    "MLLOG_CONFIG_FILENAME": ("a_recipe.yaml", "mlperf_config_filename"),
    "MLPERF_CACHE_CLEARED": ("false", "mlperf_cache_cleared"),
    "MLLOG_OUTPUT_FILE": ("/results/mlperf_logging.out", "mlperf_output_file"),
}


def _load(recipe):
    """The params the runtime hands the patch: the recipe over the module defaults."""
    from primus.core.config.primus_config import get_module_config, load_primus_config

    return get_module_config(load_primus_config(recipe), "pre_trainer").params


def _launch(monkeypatch, skip=()):
    for variable, (value, _) in LAUNCH.items():
        if variable in skip:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)


def _resolve(params):
    return patches.resolve_submission_claims(params, patches.mlperf_benchmark_name(params))


@pytest.fixture
def _derived_recipe(tmp_path):
    """Write a copy of a shipped recipe with some keys of its overrides changed; return its path."""
    import yaml

    def derive(recipe, **changes):
        document = yaml.safe_load(recipe.read_text())
        document["modules"]["pre_trainer"]["overrides"].update(changes)
        path = tmp_path / recipe.name
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        return path

    return derive


class TestShippedRecipes:
    """Both Flux MLPerf recipes, loaded the way a run loads them, with the launch variables set and unset."""

    def test_the_recipes_are_found(self):
        assert [recipe.name for recipe in RECIPES] == [
            "flux_12b_ddp_energon_schnell_resample_local_spec_fp8_mlperf.yaml",
            "flux_12b_ddp_energon_schnell_resample_te_spec_fp8_mlperf.yaml",
        ]

    @pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
    def test_a_launch_that_exports_the_variables_states_the_claims(self, monkeypatch, recipe):
        _launch(monkeypatch)

        claims = _resolve(_load(recipe))

        assert (claims.org, claims.division, claims.platform, claims.status, claims.config_filename) == (
            "AMD",
            "closed",
            "MI355X",
            "onprem",
            "a_recipe.yaml",
        )
        assert claims.cache_cleared is False
        assert claims.output_file == "/results/mlperf_logging.out"
        assert claims.precisions == {
            "lowest_numerical_precision_in_linear": "fp8",
            "lowest_numerical_precision_in_attn": "bfloat16",
            "lowest_numerical_precision_in_comm": "bfloat16",
        }

    @pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
    def test_a_launch_that_exports_nothing_is_refused_naming_the_keys(self, monkeypatch, recipe):
        _launch(monkeypatch, skip=LAUNCH)

        with pytest.raises(RuntimeError) as refusal:
            _resolve(_load(recipe))

        message = str(refusal.value)
        for _, key in LAUNCH.values():
            assert key in message
        # the recipe states the precisions itself, and they agree with its switches
        assert "lowest_numerical_precision" not in message

    @pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
    @pytest.mark.parametrize("variable", list(LAUNCH))
    def test_each_variable_reaches_its_own_key(self, monkeypatch, recipe, variable):
        _launch(monkeypatch, skip=(variable,))

        with pytest.raises(RuntimeError) as refusal:
            _resolve(_load(recipe))

        # the only key missing is the one the variable feeds
        missing = str(refusal.value).split("missing: ", 1)[1].split(".", 1)[0]
        assert missing.split(" ")[0] == LAUNCH[variable][1]

    @pytest.mark.parametrize(
        "spec, changes, refused",
        [
            pytest.param("local_spec", dict(fp8=None), LINEAR, id="local-fp8-unset"),
            pytest.param("local_spec", dict(enable_turbo_attention_float8=True), ATTN, id="local-turbo-fp8"),
            pytest.param(
                "local_spec",
                dict(use_turbo_attention=False, enable_turbo_attention_float8=True),
                ATTN,
                id="local-turbo-fp8-without-use-turbo-attention",
            ),
            pytest.param("local_spec", dict(fp8_dot_product_attention=True), ATTN, id="local-fp8-attention"),
            pytest.param("local_spec", dict(fp8_param_gather=True), COMM, id="local-fp8-param-gather"),
            pytest.param("te_spec", dict(fp8_dot_product_attention=True), ATTN, id="te-fp8-attention"),
            pytest.param(
                "te_spec", dict(fp8=None, fp4="e2m1", fp4_recipe="mxfp4"), LINEAR, id="te-mxfp4-for-fp8"
            ),
        ],
    )
    def test_a_recipe_derived_by_changing_a_switch_is_refused(
        self, monkeypatch, _derived_recipe, spec, changes, refused
    ):
        _launch(monkeypatch)
        recipe = next(path for path in RECIPES if f"_{spec}_" in path.name)

        with pytest.raises(RuntimeError, match=f"invalid: .*{refused}="):
            _resolve(_load(_derived_recipe(recipe, **changes)))

    def test_the_local_recipe_claims_the_fp8_attention_it_runs_without_use_turbo_attention(
        self, monkeypatch, _derived_recipe
    ):
        """The local spec runs fp8 attention on enable_turbo_attention_float8 alone, so that is what it claims."""
        _launch(monkeypatch)
        recipe = next(path for path in RECIPES if "_local_spec_" in path.name)
        derived = _derived_recipe(
            recipe, use_turbo_attention=False, enable_turbo_attention_float8=True, **{ATTN: "fp8"}
        )

        claims = _resolve(_load(derived))

        assert claims.precisions["lowest_numerical_precision_in_attn"] == "fp8"

    def test_the_local_recipe_with_fp4_and_no_fp4_recipe_claims_the_mxfp4_it_runs(
        self, monkeypatch, _derived_recipe
    ):
        """The local spec runs MXFP4 for any fp4 value; it never reads fp4_recipe."""
        _launch(monkeypatch)
        recipe = next(path for path in RECIPES if "_local_spec_" in path.name)
        derived = _derived_recipe(recipe, fp8=None, fp4="e2m1", **{LINEAR: "mxfp4"})

        claims = _resolve(_load(derived))

        assert claims.precisions["lowest_numerical_precision_in_linear"] == "mxfp4"

    def test_the_local_recipe_with_fp4_is_refused_for_claiming_the_other_format(
        self, monkeypatch, _derived_recipe
    ):
        _launch(monkeypatch)
        recipe = next(path for path in RECIPES if "_local_spec_" in path.name)
        derived = _derived_recipe(recipe, fp8=None, fp4="e2m1", fp4_recipe="nvfp4", **{LINEAR: "nvfp4"})

        with pytest.raises(
            RuntimeError, match=f"invalid: .*{LINEAR}='nvfp4' but fp4 is on and {LOCAL_RUNS_MXFP4}"
        ):
            _resolve(_load(derived))

    def test_the_te_recipe_ignores_the_turbo_flag_without_use_turbo_attention(
        self, monkeypatch, _derived_recipe
    ):
        """The transformer_engine spec keeps TEDotProductAttention, so the flag alone changes nothing."""
        _launch(monkeypatch)
        recipe = next(path for path in RECIPES if "_te_spec_" in path.name)

        claims = _resolve(_load(_derived_recipe(recipe, enable_turbo_attention_float8=True)))

        assert claims.precisions["lowest_numerical_precision_in_attn"] == "bfloat16"

    @pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
    def test_the_recipes_pin_the_attention_switch_the_claim_rests_on(self, recipe):
        """The attention claim is bfloat16 because this switch is off; stating it keeps that true."""
        import yaml

        overrides = yaml.safe_load(recipe.read_text())["modules"]["pre_trainer"]["overrides"]

        assert overrides["enable_turbo_attention_float8"] is False


# ---------------------------------------------------------------------------
# What the logger emits
# ---------------------------------------------------------------------------


class TestFluxLogDisclosures:
    def test_the_claims_are_logged_as_stated(self, mllog):
        logger = _logger(_args())

        logger.log_init(seed=7)
        logger.log_hyperparams(_args())

        assert mllog.values("cache_clear") == [True]
        assert mllog.values("submission_org") == ["AMD"]
        assert mllog.values("submission_division") == ["closed"]
        assert mllog.values("submission_platform") == ["MI355X"]
        assert mllog.values("submission_status") == ["onprem"]
        assert mllog.values("lowest_numerical_precision_in_linear") == ["fp8"]
        assert mllog.values("lowest_numerical_precision_in_attn") == ["bfloat16"]
        assert mllog.values("lowest_numerical_precision_in_comm") == ["bfloat16"]
        assert mllog.values("config_filename") == ["config_8x8x32.sh"]
        assert mllog.values("seed") == [7]

    def test_the_run_shape_is_disclosed(self, mllog):
        args = _args(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=3,
            context_parallel_size=4,
            expert_model_parallel_size=5,
        )
        logger = _logger(args)

        logger.log_hyperparams(args)

        assert mllog.values("tensor_parallelism") == [2]
        assert mllog.values("pipeline_parallelism") == [3]
        assert mllog.values("context_parallelism") == [4]
        assert mllog.values("expert_parallelism") == [5]
        assert mllog.values("micro_batch_size") == [32]
        # samples between evaluations, the warmup and the clip norm the closed ruleset reads
        assert mllog.values("evaluation_frequency") == [512 * 512]
        assert mllog.values("opt_learning_rate_warmup_steps") == [1600]
        assert mllog.values("opt_gradient_clip_norm") == [1.0]

    def test_the_training_keys_are_disclosed_as_the_config_states_them(self, mllog):
        args = _args(global_batch_size=1024, eval_interval=256, lr_warmup_iters=40, clip_grad=0.5)

        _logger(args).log_hyperparams(args)

        assert mllog.values("evaluation_frequency") == [256 * 1024]
        assert mllog.values("opt_learning_rate_warmup_steps") == [40]
        assert mllog.values("opt_gradient_clip_norm") == [0.5]

    def test_cache_clear_precedes_init_start(self, mllog):
        _logger(_args()).log_init(seed=1)

        assert mllog.keys().index("cache_clear") < mllog.keys().index("init_start")

    def test_a_cache_that_was_not_cleared_is_logged_as_such(self, mllog):
        args = _args(mlperf_cache_cleared=False)

        _logger(args).log_init(seed=1)

        assert mllog.values("cache_clear") == [False]

    def test_gradient_accumulation_is_per_rank(self, mllog):
        args = _args(global_batch_size=512, micro_batch_size=32, data_parallel_size=8)
        _logger(args).log_hyperparams(args)

        assert mllog.values("gradient_accumulation_steps") == [2]

    def test_the_result_file_is_configured_with_a_stable_call_origin(self, mllog):
        _logger(_args())

        assert mllog.config_calls == [
            {"filename": CLAIMS["mlperf_output_file"], "default_stack_offset": patches._MLLOG_STACK_OFFSET}
        ]

    def test_only_rank_zero_logs_and_writes_the_file(self, mllog, monkeypatch):
        monkeypatch.setenv("RANK", "3")
        logger = _logger(_args())

        logger.log_init(seed=1)
        logger.log_hyperparams(_args())
        logger.log_init_stop_run_start()

        assert mllog.records == [] and mllog.config_calls == []

    @pytest.mark.parametrize("benchmark", ["muse_spark_open", "image_qa"])
    def test_other_benchmarks_log_the_identity_they_always_did(self, mllog, monkeypatch, benchmark):
        monkeypatch.setenv("MLLOG_SUBMISSION_PLATFORM", "MI455X")
        args = SimpleNamespace(
            global_batch_size=512, micro_batch_size=32, data_parallel_size=8, mlperf_benchmark=benchmark
        )
        logger = _logger(args, benchmark=benchmark)

        logger.log_init(seed=1)
        logger.log_hyperparams(args)

        assert mllog.values("submission_benchmark") == [benchmark]
        assert mllog.values("submission_org") == ["AMD"]
        assert mllog.values("submission_division") == ["closed"]
        assert mllog.values("submission_platform") == ["MI455X"]
        assert mllog.values("submission_status") == ["onprem"]
        for key in (
            "cache_clear",
            "lowest_numerical_precision_in_linear",
            "tensor_parallelism",
            "micro_batch_size",
            "config_filename",
            "evaluation_frequency",
            "opt_gradient_clip_norm",
        ):
            assert key not in mllog.keys()


class TestRefusalAtStartup:
    """The patch refuses before it logs anything, on every rank."""

    def _install(self, monkeypatch, args_overrides):
        mt, _ = _install_fake_megatron(monkeypatch)
        ctx = _make_ctx(mlperf_mode=True, **args_overrides)
        return mt, ctx

    @pytest.mark.parametrize("rank", ["0", "5"])
    def test_a_missing_claim_stops_the_run_on_every_rank(self, mllog, monkeypatch, rank):
        monkeypatch.setenv("RANK", rank)
        mt, ctx = self._install(monkeypatch, {"mlperf_submission_org": None})
        original_training_log = mt.training_log

        with pytest.raises(RuntimeError, match="mlperf_submission_org"):
            patches.patch_mlperf_logging(ctx)

        assert mllog.records == []
        assert mt.training_log is original_training_log
        assert not getattr(mt, "_primus_mlperf_logging_installed", False)

    def test_a_run_that_states_its_claims_installs(self, mllog, monkeypatch):
        mt, ctx = self._install(monkeypatch, {})

        patches.patch_mlperf_logging(ctx)

        assert mt._primus_mlperf_logging_installed is True
        assert mllog.values("submission_org") == ["AMD"]

    def test_a_run_without_mlperf_mode_is_not_touched(self, mllog, monkeypatch):
        """The patch's condition keeps every other run out of the refusal."""
        assert patches._mlperf_logging_enabled(_make_ctx(mlperf_mode=False)) is False
        assert patches._mlperf_logging_enabled(_make_ctx(mlperf_mode=True)) is True
