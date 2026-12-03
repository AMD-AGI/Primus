###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Megatron-Bridge backend (``framework: megatron_bridge``): pretrain, SFT and LoRA.

Post-training (SFT / LoRA) uses ``HFDatasetConfig(dataset_name, process_example_fn)``.
``process_example_fn`` is a Python callable, so it cannot be set from YAML: for a
new schema the agent generates (1) a pure-Python ``process_example`` and (2) a
thin recipe that wraps an upstream finetune flavor and swaps in the new
``HFDatasetConfig``. Primus resolves it via ``recipe: primus.backends.megatron_bridge.recipes.<pkg>``.

Pretraining reads Megatron indexed data (``<prefix>.bin/.idx``) like the Megatron backend.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List

from primus.agents.dataset_agent.backends.base import (
    BackendPlugin,
    Context,
    Recommendation,
    RepoFile,
    dump_yaml,
    experiment_yaml,
    median_tokens,
    preprocess_commands,
    pretrain_texts,
    suggest_seq_length,
)
from primus.agents.dataset_agent.canonical import CanonicalType, Stage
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

RECIPES = "primus/backends/megatron_bridge/recipes"
BRIDGE_SRC = "third_party/Megatron-Bridge/src/megatron/bridge"
DEFAULT_BASE_RECIPE = "llama.llama3"
DEFAULT_BASE_FLAVOR = "llama3_8b_finetune_config"
DEFAULT_MODEL_YAML = "llama3_8b.yaml"
DEFAULT_PRETRAIN_FLAVOR = "qwen3_8b_pretrain_config"
DEFAULT_PRETRAIN_MODEL_YAML = "qwen3_8b.yaml"
NO_MARKER = "\0never-matches\0"  # processor.py is import-free; execute it whole
PACKING_MEDIAN_RATIO = 4
LARGE_DATASET_ROWS = 1_000_000


def render_processor(ctx: Context) -> str:
    return (
        GENERATED_BANNER
        + f'"""Megatron-Bridge ``process_example_fn`` for {ctx.dataset}.\n\n'
        + "Pure Python (no Bridge imports) so it can be unit tested without Megatron installed.\n"
        + "Single-turn only: Bridge's HFDatasetBuilder consumes one ``input``/``output`` pair per row.\n"
        + '"""\n\n'
        + runtime_source()
        + "\n"
        + mapping_constants(ctx.mapping)
        + '''

def _render_input(sample):
    """Prompt text (everything the model reads but is not trained to produce)."""
    if CANONICAL == "instruction":
        parts = []
        if sample.get("system"):
            parts.append(sample["system"])
        parts.append("### Instruction:\\n" + sample["instruction"])
        if sample.get("input"):
            parts.append("### Input:\\n" + sample["input"])
        return "\\n\\n".join(parts) + "\\n\\n### Response:"
    # chat: render every turn before the last assistant reply
    messages = sample["messages"]
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    lines = ["%s: %s" % (m["role"], m["content"]) for m in messages[:last]]
    return "\\n".join(lines) + "\\nassistant:"


def _target(sample):
    if CANONICAL == "instruction":
        return sample["output"]
    messages = sample["messages"]
    return messages[max(i for i, m in enumerate(messages) if m["role"] == "assistant")]["content"]


def process_example(example, tokenizer=None):
    """Raw HF row -> ``{"input", "output", "original_answers"}`` (ProcessExampleOutput)."""
    sample = normalize_row(example, CANONICAL, FIELDS, CHAT_STYLE)
    if sample is None or (CANONICAL == "chat" and not any(m["role"] == "assistant" for m in sample["messages"])):
        return {"input": "", "output": "", "original_answers": []}
    output = _target(sample)
    return {"input": _render_input(sample), "output": output, "original_answers": [output]}
'''
    )


def render_recipe(ctx: Context) -> str:
    base_recipe = ctx.options.get("bridge_base_recipe", DEFAULT_BASE_RECIPE)
    base_flavor = ctx.options.get("bridge_base_flavor", DEFAULT_BASE_FLAVOR)
    flavor = f"{ctx.module_name}_finetune_config"
    return (
        GENERATED_BANNER
        + f'"""Megatron-Bridge recipe: an upstream finetune flavor trained on {ctx.dataset}.\n\n'
        + "Use in a Primus experiment YAML:\n"
        + f"    recipe: primus.backends.megatron_bridge.recipes.{ctx.module_name}\n"
        + f"    flavor: {flavor}\n"
        + f"    base_recipe: {base_recipe}      # must match your `model:` YAML\n"
        + f"    base_flavor: {base_flavor}\n"
        + '"""\n\n'
        + f'''import importlib

from megatron.bridge.recipes.utils.finetune_utils import default_squad_config

from .processor import DATASET_ID, HF_CONFIG, process_example

BASE_RECIPE = {base_recipe!r}
BASE_FLAVOR = {base_flavor!r}


def _load_base(recipe, flavor):
    tried = []
    for prefix in ("primus.backends.megatron_bridge.recipes", "megatron.bridge.recipes"):
        path = prefix + "." + recipe
        tried.append(path)
        try:
            module = importlib.import_module(path)
        except ImportError:
            continue
        if hasattr(module, flavor):
            return getattr(module, flavor)
    raise ImportError("base recipe %r / flavor %r not found; tried %s" % (recipe, flavor, tried))


def {flavor}(**kwargs):
    """Build the base finetune ConfigContainer, then swap in this dataset."""
    base = _load_base(kwargs.pop("base_recipe", BASE_RECIPE), kwargs.pop("base_flavor", BASE_FLAVOR))
    cfg = base(**kwargs)
    seq_length = getattr(cfg.dataset, "seq_length", None) or kwargs.get("seq_length", 2048)
    # Reuse upstream's finetune dataloader / packing / validation defaults, replace only the data source.
    dataset = default_squad_config(seq_length, bool(kwargs.get("packed_sequence", False)))
    dataset.dataset_name = DATASET_ID
    dataset.dataset_subset = HF_CONFIG
    dataset.process_example_fn = process_example
    cfg.dataset = dataset
    return cfg
'''
    )


class MegatronBridgePlugin(BackendPlugin):
    name = "megatron_bridge"
    stages = (Stage.PRETRAIN, Stage.SFT, Stage.LORA)

    def _paths(self, ctx: Context) -> Dict[str, str]:
        pkg = f"{RECIPES}/{ctx.module_name}"
        return {"init": f"{pkg}/__init__.py", "processor": f"{pkg}/processor.py"}

    # ------------------------------------------------------------------ files
    def generated_files(self, ctx: Context) -> List[RepoFile]:
        if ctx.stage is Stage.PRETRAIN:
            overrides, module_key, cfg, model = (
                self._pretrain_overrides(ctx),
                "pre_trainer",
                "pretrain_trainer.yaml",
                DEFAULT_PRETRAIN_MODEL_YAML,
            )
            files: List[RepoFile] = []
        else:
            overrides, module_key, cfg, model = (
                self._posttrain_overrides(ctx),
                "post_trainer",
                "sft_trainer.yaml",
                DEFAULT_MODEL_YAML,
            )
            paths = self._paths(ctx)
            files = [
                RepoFile(
                    paths["processor"], render_processor(ctx), "process_example_fn for the dataset schema"
                ),
                RepoFile(
                    paths["init"], render_recipe(ctx), "Recipe wrapping an upstream flavor with this dataset"
                ),
            ]
        exp = experiment_yaml(
            exp_name=f"{ctx.slug}_bridge_{ctx.stage.value}",
            module_key=module_key,
            framework="megatron_bridge",
            config=cfg,
            model="${PRIMUS_MODEL:%s}" % model,
            overrides=overrides,
        )
        files.append(
            RepoFile(
                f"examples/megatron_bridge/configs/dataset_agent/{ctx.slug}_{ctx.stage.value}.yaml",
                dump_yaml(
                    exp,
                    [
                        "Generated by primus.agents.dataset_agent",
                        f"dataset={ctx.dataset} stage={ctx.stage.value} backend=megatron_bridge",
                        "model / base_recipe / base_flavor must describe the same model.",
                    ],
                ),
                "Experiment config wired to this dataset",
            )
        )
        return files

    # -------------------------------------------------------------- overrides
    def _posttrain_overrides(self, ctx: Context) -> Dict[str, Any]:
        texts = self._pair_texts(ctx)
        seq = suggest_seq_length(ctx, texts) or ctx.seq_length
        overrides: Dict[str, Any] = {
            "recipe": f"primus.backends.megatron_bridge.recipes.{ctx.module_name}",
            "flavor": f"{ctx.module_name}_finetune_config",
            "base_recipe": ctx.options.get("bridge_base_recipe", DEFAULT_BASE_RECIPE),
            "base_flavor": ctx.options.get("bridge_base_flavor", DEFAULT_BASE_FLAVOR),
            # The model YAML carries `dataset.dataset_name: rajpurkar/squad`, merged AFTER the recipe runs,
            # so it must be overridden here or the run silently trains on SQuAD.
            "dataset": {"dataset_name": ctx.dataset},
            "seq_length": seq,
            "peft": "lora" if ctx.stage is Stage.LORA else "none",
        }
        if ctx.mapping.config:
            overrides["dataset"]["dataset_subset"] = ctx.mapping.config
        med = median_tokens(ctx, texts)
        overrides["packed_sequence"] = bool(med is not None and med < seq / PACKING_MEDIAN_RATIO)
        return overrides

    def _pretrain_overrides(self, ctx: Context) -> Dict[str, Any]:
        texts = pretrain_texts(ctx)
        return {
            "flavor": ctx.options.get("bridge_pretrain_flavor", DEFAULT_PRETRAIN_FLAVOR),
            "dataset": None,
            "mock": False,
            "data_paths": f"./data/{ctx.slug}/{ctx.slug}_text_document",
            "train_data_path": None,
            "valid_data_path": None,
            "test_data_path": None,
            "seq_length": suggest_seq_length(ctx, texts) or ctx.seq_length,
        }

    def _pair_texts(self, ctx: Context) -> List[str]:
        if ctx.canonical is CanonicalType.TEXT:
            return []
        proc = self._exec_processor(render_processor(ctx))
        return [(o["input"] + " " + o["output"]) for o in map(proc, ctx.rows) if o["output"]]

    @staticmethod
    def _exec_processor(source: str):
        return exec_pure_part(source, NO_MARKER)["process_example"]

    # ----------------------------------------------------------------- checks
    def checks(self, ctx: Context, files: Dict[str, str]) -> List[CheckResult]:
        if ctx.stage is Stage.PRETRAIN:
            return self._pretrain_checks(ctx)
        paths = self._paths(ctx)
        results: List[CheckResult] = []

        # 1. processor contract (executed for real, without Megatron)
        source = files.get(paths["processor"])
        if source is None:
            return [fail("bridge_processor_present", f"{paths['processor']} was not generated")]
        try:
            process = self._exec_processor(source)
        except Exception as exc:
            return [fail("bridge_processor_contract", f"could not execute processor: {exc!r}")]
        outputs = [process(r) for r in ctx.rows]
        bad_shape = sum(
            not (
                isinstance(o, dict)
                and isinstance(o.get("input"), str)
                and isinstance(o.get("output"), str)
                and o.get("original_answers") == [o["output"]]
            )
            for o in outputs
        )
        empty = sum(not (o["input"].strip() and o["output"].strip()) for o in outputs)
        n = max(len(outputs), 1)
        if bad_shape:
            results.append(
                fail("bridge_processor_contract", f"{bad_shape}/{n} outputs violate ProcessExampleOutput")
            )
        elif empty / n > 0.02:
            results.append(
                fail("bridge_processor_contract", f"{empty}/{n} rows produce an empty input or output")
            )
        else:
            results.append(
                ok(
                    "bridge_processor_contract",
                    f"{n - empty}/{n} rows -> valid {{input, output, original_answers}}",
                )
            )
        if ctx.canonical is CanonicalType.CHAT:
            multi = sum(1 for s in ctx.normalized if sum(m["role"] == "assistant" for m in s["messages"]) > 1)
            if multi:
                results.append(
                    fail(
                        "bridge_multi_turn_collapse",
                        f"{multi}/{len(ctx.normalized)} conversations are multi-turn; only the LAST assistant reply is trained "
                        "(Bridge's HFDatasetBuilder is single-turn). Use the megatron backend for per-turn supervision.",
                        severity="warn",
                    )
                )

        # 2. recipe wrapper is valid Python and exposes the flavor Primus will call
        recipe_src = files.get(paths["init"], "")
        flavor = f"{ctx.module_name}_finetune_config"
        try:
            tree = ast.parse(recipe_src)
            funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            results.append(
                ok("bridge_recipe_flavor", f"exposes {flavor}()")
                if flavor in funcs
                else fail(
                    "bridge_recipe_flavor",
                    f"{flavor}() not defined in generated recipe (found {sorted(funcs)})",
                )
            )
        except SyntaxError as exc:
            results.append(fail("bridge_recipe_flavor", f"recipe has a syntax error: {exc}"))

        # 3. upstream API the wrapper relies on still exists in the vendored Megatron-Bridge
        results += self._upstream_contract(ctx)

        # 4. Bridge asserts a train/training split exists
        if ctx.profile and ctx.profile.available_splits:
            has_train = any(s in ("train", "training") for s in ctx.profile.available_splits)
            results.append(
                ok("bridge_train_split", "dataset has a train split")
                if has_train
                else fail(
                    "bridge_train_split",
                    f"splits {ctx.profile.available_splits}: Bridge requires 'train' or 'training'",
                )
            )
        results += token_length_checks(
            [o["input"] + " " + o["output"] for o in outputs if o["output"]],
            ctx.tokenizer,
            ctx.seq_length,
            "input+output tokens",
        )
        return results

    def _upstream_contract(self, ctx: Context) -> List[CheckResult]:
        root = Path(ctx.repo_root)
        # Submodules are not populated in a fresh git worktree: read third_party from the user's checkout.
        bridge = Path(ctx.options.get("upstream_root", root)) / BRIDGE_SRC
        if not bridge.is_dir():
            return [
                ok(
                    "bridge_upstream_api",
                    "third_party/Megatron-Bridge not checked out; API contract not verified",
                    severity="info",
                )
            ]
        problems = []
        finetune = bridge / "recipes/utils/finetune_utils.py"
        hf_ds = bridge / "data/builders/hf_dataset.py"
        if not finetune.is_file() or "def default_squad_config" not in finetune.read_text(encoding="utf-8"):
            problems.append("default_squad_config() missing in finetune_utils.py")
        if not hf_ds.is_file():
            problems.append("data/builders/hf_dataset.py missing")
        else:
            text = hf_ds.read_text(encoding="utf-8")
            problems += [
                f"HFDatasetConfig.{f} missing"
                for f in ("dataset_name", "dataset_subset", "process_example_fn")
                if f not in text
            ]
        base = ctx.options.get("bridge_base_recipe", DEFAULT_BASE_RECIPE)
        flavor = ctx.options.get("bridge_base_flavor", DEFAULT_BASE_FLAVOR)
        candidates = [
            bridge / "recipes" / (base.replace(".", "/") + ".py"),
            root / RECIPES / (base.replace(".", "/") + ".py"),
        ]
        base_file = next((c for c in candidates if c.is_file()), None)
        if base_file is None:
            problems.append(f"base recipe module '{base}' not found")
        elif f"def {flavor}" not in base_file.read_text(encoding="utf-8"):
            problems.append(f"base flavor '{flavor}' not defined in {base_file.name}")
        return [
            (
                fail("bridge_upstream_api", "; ".join(problems))
                if problems
                else ok(
                    "bridge_upstream_api", f"HFDatasetConfig / default_squad_config / {base}:{flavor} found"
                )
            )
        ]

    def _pretrain_checks(self, ctx: Context) -> List[CheckResult]:
        texts = pretrain_texts(ctx)
        results = [
            (
                ok(
                    "pretrain_text_nonempty",
                    f"{len(texts)}/{len(ctx.normalized)} rows are non-blank documents",
                )
                if texts
                else fail("pretrain_text_nonempty", "no non-blank documents after flattening")
            )
        ]
        if ctx.canonical is not CanonicalType.TEXT:
            results.append(
                fail(
                    "pretrain_native_shape",
                    f"'{ctx.canonical.value}' data is flattened to text for pretraining",
                    severity="warn",
                )
            )
        return results + token_length_checks(texts, ctx.tokenizer, ctx.seq_length, "document tokens")

    # --------------------------------------------------------- recommendation
    def recommend(self, ctx: Context, files: List[RepoFile], checks: List[CheckResult]) -> Recommendation:
        import yaml

        overlay = next((yaml.safe_load(f.content) for f in files if f.path.endswith(".yaml")), {})
        cfg_path = f"examples/megatron_bridge/configs/dataset_agent/{ctx.slug}_{ctx.stage.value}.yaml"

        if ctx.stage is Stage.PRETRAIN:
            tok = ctx.tokenizer_name or "<hf-tokenizer-id-matching-your-model>"
            jsonl = f"./data/{ctx.slug}/{ctx.slug}.{ctx.mapping.split}.jsonl"
            prefix = f"./data/{ctx.slug}/{ctx.slug}"
            warnings = [
                "Tokenize with the tokenizer of the model you train.",
                f"flavor defaults to '{DEFAULT_PRETRAIN_FLAVOR}' (qwen3_8b); set `flavor` and `model` to match your model.",
            ]
            if ctx.canonical is not CanonicalType.TEXT:
                warnings.append(
                    "Dataset is not raw text; it is flattened to plain text for pretraining (unusual)."
                )
            return Recommendation(
                backend=self.name,
                stage=ctx.stage,
                supported=True,
                summary="Megatron-Bridge pretrain on tokenized indexed data (mock off)",
                overlay=overlay,
                commands=preprocess_commands(ctx, jsonl, prefix, tok)
                + [f"primus-cli direct -- train pretrain --config {cfg_path}"],
                warnings=warnings,
                notes=[
                    "data_paths takes the Megatron prefix without .bin/.idx; a string is normalized to a list."
                ],
                files=files,
                needs_materialize=True,
            )

        warnings = [
            "Bridge preprocesses the FULL split to cached jsonl (process_example_fn runs in-process, no streaming); "
            "the cache is keyed by dataset name with rewrite=False, so after changing the processor delete the cached "
            "dataset directory or the old output is reused silently.",
            "The model YAML ships `dataset.dataset_name: rajpurkar/squad`; the generated config overrides it - keep that override.",
            "Bridge requires a 'train' (or 'training') split; validation is split 10% off train unless the config changes val_proportion.",
        ]
        if ctx.profile and ctx.profile.num_rows and ctx.profile.num_rows > LARGE_DATASET_ROWS:
            warnings.append(
                f"Dataset has ~{ctx.profile.num_rows:,} rows; consider HFDatasetConfig.split='train[:N]' to cap preprocessing time."
            )
        if ctx.mapping.split != "train":
            warnings.append(
                f"Dataset sample came from split '{ctx.mapping.split}', but Bridge will read 'train'/'training'."
            )
        notes = [
            f"Base recipe {overlay['modules']['post_trainer']['overrides']['base_recipe']}:"
            f"{overlay['modules']['post_trainer']['overrides']['base_flavor']} must match the model YAML.",
            "Single-turn: each row becomes one input/output pair; loss is on the output only.",
        ]
        if ctx.stage is Stage.LORA:
            notes.append(
                "LoRA via `peft: lora` (adapter dim/alpha follow the Bridge PEFT defaults; see llama3_8b_lora_posttrain.yaml)."
            )
        return Recommendation(
            backend=self.name,
            stage=ctx.stage,
            supported=True,
            summary=f"Megatron-Bridge {'LoRA' if ctx.stage is Stage.LORA else 'SFT'} via generated recipe ds_{ctx.slug}",
            overlay=overlay,
            commands=[f"primus-cli direct -- train posttrain --config {cfg_path}"],
            warnings=warnings,
            notes=notes,
            files=files,
        )
