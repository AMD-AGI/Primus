###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Offline unit tests for the dataset agent: schema inference, validation and backend plugins."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from primus.agents.dataset_agent.backends import (  # noqa: E402
    available_backends,
    get_plugin,
)
from primus.agents.dataset_agent.backends.base import Context  # noqa: E402
from primus.agents.dataset_agent.canonical import (  # noqa: E402
    CanonicalType,
    SchemaMapping,
    Stage,
    normalize,
    slugify,
)
from primus.agents.dataset_agent.checks import generic_checks  # noqa: E402
from primus.agents.dataset_agent.infer import (  # noqa: E402
    choose_mapping,
    infer_candidates,
)
from primus.agents.dataset_agent.pipeline import RunConfig, plan, run  # noqa: E402
from primus.agents.dataset_agent.primus_sft import default_repo_root  # noqa: E402
from primus.agents.dataset_agent.profile import (  # noqa: E402
    DatasetProfile,
    load_profile,
    observe_columns,
)

REPO = default_repo_root()


def _profile(rows, name="ds/x", splits=("train", "validation")):
    return DatasetProfile(
        dataset=name,
        config=None,
        split="train",
        source="local",
        rows=rows,
        columns=observe_columns(rows),
        available_splits=list(splits),
    )


ALPACA = [
    {"instruction": f"Do thing {i}", "input": "ctx" if i % 2 else "", "output": f"Done {i}"}
    for i in range(40)
]
CHAT = [
    {
        "messages": [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": f"hi {i}"},
            {"role": "assistant", "content": f"hello {i}"},
        ]
    }
    for i in range(40)
]
SHAREGPT = [
    {"conversations": [{"from": "human", "value": f"q{i}"}, {"from": "gpt", "value": f"a{i}"}]}
    for i in range(40)
]
SQUAD = [
    {"context": f"ctx {i}", "question": f"q {i}?", "answers": {"text": [f"ans {i}"], "answer_start": [0]}}
    for i in range(40)
]
TEXT_WITH_BLANKS = [{"text": "" if i % 3 == 0 else f"document number {i} with some words"} for i in range(60)]
ODD = [{"id": i, "dialog_text": [f"q{i}", f"a{i}"]} for i in range(40)]


def _best(rows, stage):
    mapping, _ = choose_mapping(infer_candidates(_profile(rows)), stage)
    return mapping


# --------------------------------------------------------------------------- inference


@pytest.mark.parametrize(
    "rows,stage,canonical,fields",
    [
        (
            ALPACA,
            Stage.SFT,
            CanonicalType.INSTRUCTION,
            {"instruction": "instruction", "output": "output", "input": "input"},
        ),
        (CHAT, Stage.SFT, CanonicalType.CHAT, {"messages": "messages"}),
        (SHAREGPT, Stage.LORA, CanonicalType.CHAT, {"messages": "conversations"}),
        (
            SQUAD,
            Stage.SFT,
            CanonicalType.INSTRUCTION,
            {"instruction": "question", "output": "answers.text.0", "input": "context"},
        ),
        (TEXT_WITH_BLANKS, Stage.PRETRAIN, CanonicalType.TEXT, {"text": "text"}),
    ],
)
def test_infer_common_layouts(rows, stage, canonical, fields):
    mapping = _best(rows, stage)
    assert mapping is not None
    assert mapping.canonical is canonical
    assert mapping.fields == fields
    assert mapping.confidence >= 0.7


def test_sharegpt_chat_style_detected():
    assert _best(SHAREGPT, Stage.SFT).chat_style == "sharegpt"


def test_raw_text_cannot_be_used_for_sft():
    assert _best(TEXT_WITH_BLANKS, Stage.SFT) is None


def test_unknown_layout_is_not_guessed():
    assert infer_candidates(_profile(ODD)) == []


def test_ambiguous_columns_get_low_confidence():
    rows = [{"prompt": "p", "question": "q", "response": "r", "output": "o"} for _ in range(30)]
    assert _best(rows, Stage.SFT).confidence < 0.75


def test_instruction_data_is_flattened_for_pretrain_with_lower_confidence():
    mapping = _best(ALPACA, Stage.PRETRAIN)
    assert mapping.canonical is CanonicalType.INSTRUCTION
    assert mapping.confidence < 0.95 and "flattened" in mapping.rationale


def test_mapping_validation_rejects_missing_and_unknown_fields():
    with pytest.raises(ValueError):
        SchemaMapping(dataset="d", canonical="instruction", fields={"instruction": "a"})
    with pytest.raises(ValueError):
        SchemaMapping(dataset="d", canonical="text", fields={"text": "a", "bogus": "b"})


# ------------------------------------------------------------------------ normalization


def test_normalize_squad_alpaca_and_sharegpt():
    squad = _best(SQUAD, Stage.SFT)
    assert normalize(SQUAD[3], squad) == {"instruction": "q 3?", "output": "ans 3", "input": "ctx 3"}
    chat = _best(SHAREGPT, Stage.SFT)
    assert normalize(SHAREGPT[1], chat)["messages"] == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    alpaca = _best(ALPACA, Stage.SFT)
    assert "input" not in normalize(ALPACA[0], alpaca)  # empty optional fields are dropped


def test_llm_style_indexed_paths_work_for_unknown_layouts():
    mapping = SchemaMapping(
        dataset="d",
        canonical="instruction",
        fields={"instruction": "dialog_text.0", "output": "dialog_text.1"},
    )
    assert normalize(ODD[2], mapping) == {"instruction": "q2", "output": "a2"}


# ------------------------------------------------------------------------------ checks


def test_generic_checks_pass_for_clean_data():
    results = generic_checks(CHAT, _best(CHAT, Stage.SFT))
    assert not [r for r in results if r.blocking], [r for r in results if r.blocking]


def test_chat_must_end_with_assistant_and_blank_text_is_tolerated():
    bad = [
        {
            "messages": [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "y"},
                {"role": "user", "content": "z"},
            ]
        }
    ] * 30
    mapping = SchemaMapping(dataset="d", canonical="chat", fields={"messages": "messages"})
    assert any(r.name == "canonical_samples_valid" and r.blocking for r in generic_checks(bad, mapping))

    text_map = _best(TEXT_WITH_BLANKS, Stage.PRETRAIN)
    results = generic_checks(TEXT_WITH_BLANKS, text_map)
    assert not [r for r in results if r.blocking]
    assert any(r.name == "blank_rows" for r in results)


def test_missing_mapped_field_is_blocking():
    mapping = SchemaMapping(dataset="d", canonical="text", fields={"text": "nope"})
    assert any(
        r.name == "mapped_fields_resolve" and r.blocking for r in generic_checks(TEXT_WITH_BLANKS, mapping)
    )


# ---------------------------------------------------------------------- backend plugins


def _ctx(rows, stage, backend_rows_name="ds/x", repo_root=REPO, profile=None, mapping=None, **options):
    prof = profile or _profile(rows, backend_rows_name)
    if mapping is None:
        mapping, _ = choose_mapping(infer_candidates(prof), stage)
    return Context(
        dataset=backend_rows_name,
        mapping=mapping,
        rows=rows,
        stage=stage,
        repo_root=Path(repo_root),
        profile=prof,
        options={"upstream_root": str(REPO), **options},
    )


def test_registry_has_the_three_backends():
    assert set(available_backends()) == {"megatron", "megatron_bridge", "torchtitan"}
    assert get_plugin("bridge").name == "megatron_bridge"
    with pytest.raises(KeyError):
        get_plugin("nope")


def test_megatron_sft_uses_real_primus_schema_and_stays_on_hub_when_native():
    ctx = _ctx(ALPACA, Stage.SFT)
    _, checks, rec = plan(get_plugin("megatron"), ctx)
    assert not [c for c in checks if c.blocking]
    assert any(c.name == "native_schema_compat" and c.passed for c in checks)
    o = rec.overlay["modules"]["post_trainer"]["overrides"]
    assert o["sft_dataset_name"] == "ds/x" and o["sft_conversation_format"] == "alpaca"
    assert not rec.needs_materialize


def test_megatron_lora_adds_lora_block_and_sharegpt_requires_materialize():
    ctx = _ctx(SHAREGPT, Stage.LORA)
    _, checks, rec = plan(get_plugin("megatron"), ctx)
    assert rec.overlay["modules"]["post_trainer"]["overrides"]["lora"]["enabled"] is True
    assert rec.needs_materialize  # `conversations` is not understood by SFTSample.from_mapping
    assert any(c.name == "native_schema_compat" and not c.passed and c.severity == "warn" for c in checks)
    assert any(c.name == "materialized_native_compat" and c.passed for c in checks)


def test_megatron_non_train_split_and_config_force_materialize():
    prof = _profile(CHAT, splits=("train_sft",))
    prof.split, prof.config = "train_sft", "sub"
    ctx = _ctx(CHAT, Stage.SFT, profile=prof)
    ctx.mapping.split, ctx.mapping.config = "train_sft", "sub"
    _, _, rec = plan(get_plugin("megatron"), ctx)
    assert rec.needs_materialize
    assert "--split train_sft" in " ".join(rec.commands) and "--config sub" in " ".join(rec.commands)


def test_megatron_pretrain_turns_mock_off_and_points_at_indexed_data():
    ctx = _ctx(TEXT_WITH_BLANKS, Stage.PRETRAIN)
    _, checks, rec = plan(get_plugin("megatron"), ctx)
    o = rec.overlay["modules"]["pre_trainer"]["overrides"]
    assert o["mock_data"] is False and o["data_path"].endswith("_text_document")
    assert any("preprocess_data.py" in c for c in rec.commands)
    assert not [c for c in checks if c.blocking]


@pytest.mark.parametrize("backend", ["megatron", "megatron_bridge", "torchtitan"])
def test_raw_text_is_refused_for_posttraining(backend):
    # reachable only with an explicit text mapping (inference itself refuses, see the next test)
    text_mapping = SchemaMapping(dataset="ds/x", canonical="text", fields={"text": "text"}, source="user")
    ctx = _ctx(TEXT_WITH_BLANKS, Stage.SFT, mapping=text_mapping)
    files, _, rec = plan(get_plugin(backend), ctx)
    assert not rec.supported and files == []


def test_text_only_dataset_with_sft_fails_with_an_actionable_message(tmp_path):
    from primus.agents.dataset_agent.pipeline import NoSchemaError

    src = tmp_path / "t.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in TEXT_WITH_BLANKS), encoding="utf-8")
    with pytest.raises(NoSchemaError, match="only has raw text.*--stage pretrain"):
        run(RunConfig(dataset=str(src), backend="megatron", stage=Stage.SFT, out_dir=tmp_path / "o"))


def test_torchtitan_has_no_posttraining_path():
    ctx = _ctx(ALPACA, Stage.LORA)
    files, _, rec = plan(get_plugin("torchtitan"), ctx)
    assert not rec.supported and files == [] and "megatron" in " ".join(rec.notes)


def test_torchtitan_generates_registration_that_executes_and_matches():
    ctx = _ctx(TEXT_WITH_BLANKS, Stage.PRETRAIN)
    files, checks, rec = plan(get_plugin("torchtitan"), ctx)
    module = next(f for f in files if f.path.endswith(f"{ctx.module_name}.py"))
    ast.parse(module.content)
    assert "text_datasets.DATASETS[TRAIN_NAME]" in module.content and "DATASETS[EVAL_NAME]" in module.content
    assert not [c for c in checks if c.blocking]
    o = rec.overlay["modules"]["pre_trainer"]["overrides"]
    assert o["training"]["mock_data"] is False and o["training"]["dataset"] == ctx.slug
    assert o["experimental"]["custom_import"].endswith(ctx.module_name)


def test_bridge_posttrain_generates_valid_processor_and_recipe():
    ctx = _ctx(SQUAD, Stage.LORA)
    files, checks, rec = plan(get_plugin("megatron_bridge"), ctx)
    assert not [c for c in checks if c.blocking], [c for c in checks if c.blocking]
    processor = next(f for f in files if f.path.endswith("processor.py"))
    ns: dict = {}
    exec(compile(processor.content, "<p>", "exec"), ns)
    out = ns["process_example"](SQUAD[0])
    assert out["output"] == "ans 0" and out["original_answers"] == ["ans 0"] and "ctx 0" in out["input"]
    o = rec.overlay["modules"]["post_trainer"]["overrides"]
    assert (
        o["peft"] == "lora" and o["dataset"]["dataset_name"] == "ds/x"
    )  # overrides the model YAML's squad default
    assert o["recipe"].endswith(ctx.module_name) and o["flavor"] == f"{ctx.module_name}_finetune_config"


def test_bridge_multi_turn_chat_collapse_is_flagged():
    rows = [
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "d"},
            ]
        }
        for _ in range(30)
    ]
    ctx = _ctx(rows, Stage.SFT)
    files, checks, _ = plan(get_plugin("megatron_bridge"), ctx)
    assert any(
        c.name == "bridge_multi_turn_collapse" and c.severity == "warn" and not c.passed for c in checks
    )
    ns: dict = {}
    exec(compile(next(f for f in files if f.path.endswith("processor.py")).content, "<p>", "exec"), ns)
    out = ns["process_example"](rows[0])
    assert out["output"] == "d" and out["input"].endswith("assistant:")


def test_bridge_requires_a_train_split():
    prof = _profile(ALPACA, splits=("test",))
    ctx = _ctx(ALPACA, Stage.SFT, profile=prof)
    _, checks, _ = plan(get_plugin("megatron_bridge"), ctx)
    assert any(c.name == "bridge_train_split" and c.blocking for c in checks)


def test_generated_python_is_black_formatted():
    black = pytest.importorskip("black")
    ctx = _ctx(ALPACA, Stage.SFT)
    files, _, _ = plan(get_plugin("megatron_bridge"), ctx)
    for f in (f for f in files if f.path.endswith(".py")):
        mode = black.Mode(line_length=110, target_versions={black.TargetVersion.PY38})
        assert black.format_str(f.content, mode=mode) == f.content, f.path


# ------------------------------------------------------------------- end to end (local)


def test_pipeline_end_to_end_on_local_jsonl_writes_artifacts_and_passing_tests(tmp_path):
    src = tmp_path / "data.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in ALPACA), encoding="utf-8")
    out = tmp_path / "out"
    result = run(
        RunConfig(dataset=str(src), backend="torchtitan", stage=Stage.PRETRAIN, out_dir=out, n_rows=50)
    )
    # alpaca flattened for titan pretraining: allowed, with a warning
    assert result.recommendation.supported and result.ok
    assert result.test_report["status"] in ("passed", "skipped")
    for rel in ("recommendation.md", "overlay.yaml", "report.json", "mapping.json"):
        assert (out / rel).is_file()
    assert json.loads((out / "mapping.json").read_text())["canonical"] == "instruction"


def test_load_profile_local_dataset(tmp_path):
    src = tmp_path / "d.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in CHAT), encoding="utf-8")
    profile = load_profile(str(src), n_rows=10)
    assert profile.source == "local" and len(profile.rows) == 10 and "messages" in profile.columns


def test_slugify_is_import_safe():
    assert slugify("tatsu-lab/alpaca") == "tatsu_lab_alpaca"
    assert slugify("123/abc") == "123_abc"  # module_name prefixes ds_, so a leading digit is fine
    assert (
        Context(dataset="123/abc", mapping=None, rows=[], stage=Stage.SFT, repo_root=REPO).module_name
        == "ds_123_abc"
    )
