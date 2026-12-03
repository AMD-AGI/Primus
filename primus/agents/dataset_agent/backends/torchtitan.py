###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""TorchTitan backend (``framework: torchtitan``): pretraining only.

TorchTitan resolves ``training.dataset`` through a registry
(``torchtitan.hf_datasets.text_datasets.DATASETS``) of
``DatasetConfig(path, loader, sample_processor)``. To add a dataset we generate a
module that registers a new entry; Primus imports it via TorchTitan's
``experimental.custom_import`` hook (run before the dataloader is built).
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional

from primus.agents.dataset_agent import runtime
from primus.agents.dataset_agent.backends.base import (
    BackendPlugin,
    Context,
    Recommendation,
    RepoFile,
    dump_yaml,
    experiment_yaml,
    pretrain_texts,
    suggest_seq_length,
)
from primus.agents.dataset_agent.canonical import CanonicalType, Stage, flatten_to_text
from primus.agents.dataset_agent.checks import (
    CheckResult,
    fail,
    ok,
    token_length_checks,
)
from primus.agents.dataset_agent.codegen import (
    GENERATED_BANNER,
    exec_pure_part,
    mapping_constants,
    runtime_source,
)

MARKER = "# --- TorchTitan registration (imports torchtitan; not executed by unit checks) ---"
BUILTIN_NAMES = {"c4", "c4_test", "c4_validation"}
PKG = "primus/backends/torchtitan/dataset_ext"


def _eval_split(ctx: Context) -> Optional[str]:
    splits = ctx.profile.available_splits if ctx.profile else []
    return next((s for s in ("validation", "valid", "val", "test") if s in splits), None)


def render_module(ctx: Context) -> str:
    eval_split = _eval_split(ctx)
    registration = [
        "from datasets import load_dataset",
        "from torchtitan.hf_datasets import DatasetConfig, text_datasets",
        "",
        "",
        "def _load(dataset_path, split):",
        "    return load_dataset(dataset_path, HF_CONFIG, split=split, streaming=True)",
        "",
        "",
        f"TRAIN_NAME = {ctx.slug!r}",
        f"EVAL_NAME = {(ctx.slug + '_validation')!r}",
        "",
        "text_datasets.DATASETS[TRAIN_NAME] = DatasetConfig(",
        "    path=DATASET_ID,",
        f"    loader=partial(_load, split={ctx.mapping.split!r}),",
        "    sample_processor=process_sample,",
        ")",
    ]
    if eval_split:
        registration += [
            "text_datasets.DATASETS[EVAL_NAME] = DatasetConfig(",
            "    path=DATASET_ID,",
            f"    loader=partial(_load, split={eval_split!r}),",
            "    sample_processor=process_sample,",
            ")",
        ]
    return (
        GENERATED_BANNER
        + f'"""TorchTitan dataset registration for {ctx.dataset}.\n\n'
        + f"Enable with ``training.dataset: {ctx.slug}`` and\n"
        + f"``experimental.custom_import: primus.backends.torchtitan.dataset_ext.{ctx.module_name}``.\n"
        + '"""\n\n'
        + "from functools import partial\n\n"
        + runtime_source()
        + "\n"
        + mapping_constants(ctx.mapping)
        + "\n\n"
        + "def process_sample(sample):\n"
        + '    """Raw HF row -> the text TorchTitan tokenizes (flattened for non-text data)."""\n'
        + "    canonical = normalize_row(sample, CANONICAL, FIELDS, CHAT_STYLE)\n"
        + '    return "" if canonical is None else flatten_to_text(canonical, CANONICAL)\n'
        + "\n\n"
        + MARKER
        + "\n"
        + "\n".join(registration)
        + "\n"
    )


class TorchTitanPlugin(BackendPlugin):
    name = "torchtitan"
    stages = (Stage.PRETRAIN,)

    def compatible(self, ctx: Context):
        if ctx.stage is not Stage.PRETRAIN:
            return (
                "Primus' TorchTitan backend only ships a pretraining trainer (torchtitan_pretrain_trainer.py); "
                "there is no SFT/LoRA path.",
                "Use --backend megatron or --backend megatron_bridge for SFT / LoRA.",
            )
        return None

    def _module_path(self, ctx: Context) -> str:
        return f"{PKG}/{ctx.module_name}.py"

    def generated_files(self, ctx: Context) -> List[RepoFile]:
        if ctx.stage is not Stage.PRETRAIN:
            return []
        overrides = self._overrides(ctx)
        exp = experiment_yaml(
            exp_name=f"{ctx.slug}_titan_pretrain",
            module_key="pre_trainer",
            framework="torchtitan",
            config="pre_trainer.yaml",
            model="${PRIMUS_MODEL:llama3.1_8B.yaml}",
            overrides=overrides,
        )
        return [
            RepoFile(
                f"{PKG}/__init__.py", "", "Package for generated TorchTitan dataset registrations", True
            ),
            RepoFile(
                self._module_path(ctx), render_module(ctx), "Registers the dataset in TorchTitan's DATASETS"
            ),
            RepoFile(
                f"examples/torchtitan/configs/dataset_agent/{ctx.slug}_pretrain.yaml",
                dump_yaml(
                    exp,
                    [
                        "Generated by primus.agents.dataset_agent",
                        f"dataset={ctx.dataset} stage=pretrain backend=torchtitan",
                        "Set PRIMUS_MODEL to the TorchTitan model YAML you want.",
                    ],
                ),
                "Experiment config wired to this dataset",
            ),
        ]

    def _overrides(self, ctx: Context) -> Dict[str, Any]:
        texts = pretrain_texts(ctx)
        training = {
            "mock_data": False,
            "dataset": ctx.slug,
            "seq_len": suggest_seq_length(ctx, texts) or ctx.seq_length,
        }
        overrides: Dict[str, Any] = {
            "training": training,
            "experimental": {"custom_import": f"primus.backends.torchtitan.dataset_ext.{ctx.module_name}"},
        }
        if _eval_split(ctx):
            overrides["validation"] = {
                "enable": True,
                "dataset": f"{ctx.slug}_validation",
                "seq_len": training["seq_len"],
            }
        return overrides

    # ----------------------------------------------------------------- checks
    def checks(self, ctx: Context, files: Dict[str, str]) -> List[CheckResult]:
        source = files.get(self._module_path(ctx))
        if source is None:
            return [fail("titan_module_present", f"{self._module_path(ctx)} was not generated")]
        results: List[CheckResult] = []

        try:
            tree = ast.parse(source)
            results.append(ok("titan_module_compiles", "generated module parses"))
        except SyntaxError as exc:
            return [fail("titan_module_compiles", f"syntax error: {exc}")]
        registers = any(
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) for t in n.targets)
            for n in tree.body
        )
        results.append(
            ok("titan_registers_dataset", f"registers '{ctx.slug}' in DATASETS")
            if registers and MARKER in source
            else fail("titan_registers_dataset", "module does not assign into text_datasets.DATASETS")
        )
        results.append(
            fail("titan_name_collision", f"'{ctx.slug}' collides with a built-in dataset name")
            if ctx.slug in BUILTIN_NAMES
            else ok("titan_name_collision", "dataset name is unique", severity="info")
        )

        try:
            namespace = exec_pure_part(source, MARKER)
            process = namespace["process_sample"]
        except Exception as exc:
            return results + [
                fail("titan_sample_processor", f"could not execute generated processor: {exc!r}")
            ]
        outputs = [process(row) for row in ctx.rows]
        non_str = sum(not isinstance(o, str) for o in outputs)
        empty = sum(isinstance(o, str) and not o.strip() for o in outputs)
        expected = [
            flatten_to_text(s, ctx.canonical)
            for s in (
                runtime.normalize_row(r, ctx.canonical.value, ctx.mapping.fields, ctx.mapping.chat_style)
                for r in ctx.rows
            )
            if s
        ]
        matches = [o for o in outputs if o.strip()] == [e for e in expected if e.strip()]
        n = max(len(outputs), 1)
        if non_str or empty == len(outputs):
            results.append(fail("titan_sample_processor", f"{non_str} non-str outputs, {empty}/{n} empty"))
        elif not matches:
            results.append(
                fail("titan_sample_processor", "generated processor disagrees with the validated normalizer")
            )
        else:
            results.append(
                ok(
                    "titan_sample_processor",
                    f"{n - empty}/{n} rows -> non-empty text matching the normalizer ({empty} blank rows yield empty text)",
                )
            )
        results += token_length_checks(
            [o for o in outputs if o.strip()], ctx.tokenizer, ctx.seq_length, "document tokens"
        )
        if ctx.canonical is not CanonicalType.TEXT:
            results.append(
                fail(
                    "pretrain_native_shape",
                    f"dataset is '{ctx.canonical.value}' data; flattened to plain text for pretraining",
                    severity="warn",
                )
            )
        return results

    # --------------------------------------------------------- recommendation
    def recommend(self, ctx: Context, files: List[RepoFile], checks: List[CheckResult]) -> Recommendation:
        import yaml

        overlay = next(
            (yaml.safe_load(f.content) for f in files if f.path.endswith(".yaml") and f.content), {}
        )
        warnings = [
            "TorchTitan streams the dataset from the Hub (streaming=True): the first step needs network access and, "
            "for gated datasets, HF_TOKEN.",
            "The tokenizer comes from the TorchTitan model YAML (hf_assets_path), not from this dataset.",
            "training.mock_data defaults to true in pre_trainer.yaml; the generated config sets it to false.",
        ]
        if ctx.canonical is not CanonicalType.TEXT:
            warnings.append(
                "Dataset is not raw text; it is flattened to plain text for pretraining (unusual)."
            )
        notes = [
            "Registration happens in experimental.custom_import, which TorchTitan imports at Trainer start-up, "
            "before the dataloader is built.",
        ]
        if not _eval_split(ctx):
            notes.append(
                "No validation/test split found: validation.enable is not set. Add one if you need eval loss."
            )
        return Recommendation(
            backend=self.name,
            stage=ctx.stage,
            supported=True,
            summary=f"TorchTitan pretrain via generated DATASETS registration '{ctx.slug}'",
            overlay=overlay,
            commands=[
                f"primus-cli direct -- train pretrain --config examples/torchtitan/configs/dataset_agent/{ctx.slug}_pretrain.yaml"
            ],
            warnings=warnings,
            notes=notes,
            files=files,
        )
