###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Megatron-LM backend (``framework: megatron``): pretrain, SFT and LoRA.

* SFT / LoRA read ``sft_dataset_name`` + ``sft_conversation_format`` and map raw
  rows through ``SFTSample.from_mapping`` (``primus/backends/megatron/sft/schema.py``).
  LoRA is the same path with ``lora.enabled: true``.
* Pretrain reads Megatron indexed data (``<prefix>.bin/.idx``) from ``data_path``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from primus.agents.dataset_agent.backends.base import (
    BackendPlugin,
    Context,
    Recommendation,
    RepoFile,
    agent_command,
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
from primus.agents.dataset_agent.primus_sft import load_sft_api

NATIVE_PASS_FRACTION = 0.98
PACKING_MEDIAN_RATIO = 4  # pack when median sample < seq_length / 4


def _shape_default(ctx: Context) -> str:
    if ctx.canonical is CanonicalType.CHAT:
        return "messages"
    fields = ctx.mapping.fields
    if fields.get("output", "").startswith("answers") and "input" in fields:
        return "squad"  # question / context / answers.text[0]
    return "alpaca"


_CHOICE_CACHE: Dict[Tuple[Any, ...], str] = {}


def _format_for(ctx: Context) -> str:
    """The conversation format this dataset is rendered with. See ``choose_format``."""
    requested = ctx.options.get("conversation_format") or None  # the user's --conversation-format
    proposed = ctx.mapping.conversation_format  # the LLM layer's choice (or the user's, via the mapping)
    default = _shape_default(ctx)
    api = load_sft_api(ctx.repo_root)
    if api is None:
        return requested or proposed or default
    rows_digest = hashlib.sha1(json.dumps(ctx.normalized, sort_keys=True, default=str).encode()).hexdigest()
    key = (api["key"], rows_digest, requested, proposed, default)
    if key not in _CHOICE_CACHE:
        _CHOICE_CACHE[key] = choose_format(api, ctx.normalized, requested, proposed, default)
    return _CHOICE_CACHE[key]


def choose_format(
    api: Dict[str, Any],
    rows: List[Dict[str, Any]],
    requested: Optional[str],
    proposed: Optional[str],
    default: str,
) -> str:
    """Pick the format to render with. A format is used only if it *fits* this dataset.

    * The user asked for a format: use it if Primus has it and it fits. Otherwise it must be created, so
      return the LLM's proposal (a new formatter) or the requested name, and the checks report what is missing.
      Another existing format is never substituted for an explicit request.
    * No request: the LLM's proposal if it gave one; else the data-shape default if it fits; else the first
      existing format that fits; else the default, and the checks say that a formatter must be created.
    """
    existing = tuple(api["supported_formats"])

    def fits(name: str) -> bool:
        return name in existing and not fit_problems(api, rows, name)

    if requested:
        if fits(requested):
            return requested
        return proposed or requested
    if proposed:
        return proposed
    for name in (default, *existing):
        if fits(name):
            return name
    return default


def fit_problems(api: Dict[str, Any], rows: List[Dict[str, Any]], fmt: str) -> List[str]:
    """Why ``fmt`` cannot represent these (canonical) samples. An empty list means it fits."""
    if fmt not in api["supported_formats"]:
        return [f"'{fmt}' is not registered in create_formatter"]
    formatter = api["create_formatter"](fmt)
    problems: List[str] = []
    good, total, reasons = _native_pass(api, rows, fmt)
    if good / max(total, 1) < NATIVE_PASS_FRACTION:
        problems.append(f"only {good}/{total} samples parse ({'; '.join(reasons) or 'no rows'})")
    multi_turn, bad_masks, dropped = 0, [], []
    for row in rows:
        try:
            sample = api["SFTSample"].from_mapping(row)
            multi_turn += sample.is_multi_turn
            if (why := _mask_problem(api, formatter, row)) is not None:
                bad_masks.append(why)
            rendered = formatter.format_sample(sample).text
            texts = [sample.instruction, sample.input_text, sample.system_prompt, sample.response]
            texts += [m.content for m in sample.messages]
            lost = [t.strip() for t in texts if t and t.strip() and t.strip() not in rendered]
            if lost:
                dropped.append(lost[0][:60])
        except Exception as exc:  # a formatter that raises on a sample does not fit that sample
            bad_masks.append(f"{type(exc).__name__}: {exc}")
    limit = (1 - NATIVE_PASS_FRACTION) * max(len(rows), 1)
    if multi_turn and not getattr(formatter, "supports_messages", False):
        problems.append(f"{multi_turn} multi-turn samples would be cut to their last exchange")
    if dropped and len(dropped) > limit:
        problems.append(
            f"the format drops text from {len(dropped)}/{len(rows)} samples (e.g. {dropped[0]!r})"
        )
    if bad_masks and len(bad_masks) > limit:
        problems.append(
            f"the loss mask is wrong on {len(bad_masks)}/{len(rows)} samples ({sorted(set(bad_masks))[0]})"
        )
    return problems


def _format_defined(api: Dict[str, Any], fmt: str) -> bool:
    return fmt in api["supported_formats"]


def _undefined_format_detail(api: Dict[str, Any], fmt: str) -> str:
    return (
        f"conversation format '{fmt}' does not exist in Primus' Megatron SFT (create_formatter supports: "
        f"{', '.join(api['supported_formats'])}). Create a ConversationFormatter for this data in "
        "primus/backends/megatron/sft/formatters.py and register the name in create_formatter (the LLM layer "
        "does this on a new branch with --apply)."
    )


def _misfit_detail(api: Dict[str, Any], fmt: str, problems: List[str]) -> str:
    return (
        f"conversation format '{fmt}' exists in Primus but does not fit this dataset: {'; '.join(problems)}. "
        "Create a new formatter with a NEW name that represents this data (not one of: "
        f"{', '.join(api['supported_formats'])}), register it in create_formatter, and leave existing "
        "formatters unchanged."
    )


def _supervised_text(formatted: Any) -> str:
    return "".join(formatted.text[sp.start : sp.end] for sp in formatted.supervised_char_spans)


MIN_PROMPT_CHARS = 12  # shorter prompts can legitimately recur inside a response


def _mask_problem(api: Dict[str, Any], formatter: Any, raw: Dict[str, Any]) -> str | None:
    """Is the loss mask right? Trained-on text = the response(s), never the prompt."""
    sample = api["SFTSample"].from_mapping(raw)
    supervised = _supervised_text(formatter.format_sample(sample))
    if sample.is_multi_turn:
        assistant = [m.content.strip() for m in sample.messages if m.role == "assistant" and m.content]
        if getattr(formatter, "supports_messages", False):
            targets = assistant
            prompts = [m.content.strip() for m in sample.messages if m.role != "assistant" and m.content]
        else:  # single-turn formatters collapse a conversation to its last exchange
            targets, prompts = assistant[-1:], []
    else:
        targets, prompts = [sample.response.strip()], [sample.instruction.strip()]
    targets = [t for t in targets if t]
    if not targets:
        return "no response text to supervise"
    if any(t not in supervised for t in targets):
        return "the response text is not inside the supervised (loss) span"
    for p in prompts:
        if len(p) >= MIN_PROMPT_CHARS and p in supervised and not any(p in t for t in targets):
            return "prompt/instruction text is inside the supervised (loss) span"
    return None


def _native_pass(api: Dict[str, Any], rows: List[Dict[str, Any]], fmt: str) -> tuple[int, int, List[str]]:
    """Run rows through the real ``SFTSample.from_mapping`` + formatter."""
    formatter = api["create_formatter"](fmt)
    good, reasons = 0, []
    for row in rows:
        sample = api["SFTSample"].from_mapping(row)
        if sample.is_multi_turn:
            has_target = any(m.role == "assistant" and m.content for m in sample.messages)
        else:
            has_target = bool(sample.instruction.strip() and sample.response.strip())
        if not has_target:
            reasons.append("no instruction/response or assistant turn recognized")
            continue
        if not formatter.format_sample(sample).supervised_char_spans:
            reasons.append("formatter produced no supervised span")
            continue
        good += 1
    return good, len(rows), sorted(set(reasons))


def _rendered_texts(api: Dict[str, Any], samples: List[Dict[str, Any]], fmt: str) -> List[str]:
    formatter = api["create_formatter"](fmt)
    return [formatter.format_sample(api["SFTSample"].from_mapping(s)).text for s in samples]


class MegatronPlugin(BackendPlugin):
    name = "megatron"
    stages = (Stage.PRETRAIN, Stage.SFT, Stage.LORA)

    # ------------------------------------------------------------------ files
    def generated_files(self, ctx: Context) -> List[RepoFile]:
        rec_overrides = self._overrides(ctx)[0]
        cfg = "pre_trainer.yaml" if ctx.stage is Stage.PRETRAIN else "sft_trainer.yaml"
        module_key = "pre_trainer" if ctx.stage is Stage.PRETRAIN else "post_trainer"
        exp = experiment_yaml(
            exp_name=f"{ctx.slug}_{ctx.stage.value}",
            module_key=module_key,
            framework="megatron",
            config=cfg,
            model="${PRIMUS_MODEL:llama3_8B.yaml}",
            overrides=rec_overrides,
        )
        header = [
            "Generated by primus.agents.dataset_agent",
            f"dataset={ctx.dataset} stage={ctx.stage.value} backend=megatron",
            "Set PRIMUS_MODEL to the model YAML you want; the tokenizer must match that model.",
        ]
        return [
            RepoFile(
                path=f"examples/megatron/configs/dataset_agent/{ctx.slug}_{ctx.stage.value}.yaml",
                content=dump_yaml(exp, header),
                description="Experiment config wired to this dataset",
            )
        ]

    # ----------------------------------------------------------------- checks
    def checks(self, ctx: Context, files: Dict[str, str]) -> List[CheckResult]:
        if ctx.stage is Stage.PRETRAIN:
            return self._pretrain_checks(ctx)
        return self._sft_checks(ctx)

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
                    f"dataset is '{ctx.canonical.value}' data; it will be flattened to plain text for pretraining",
                    severity="warn",
                )
            )
        results += token_length_checks(texts, ctx.tokenizer, ctx.seq_length, "document tokens")
        return results

    def _sft_checks(self, ctx: Context) -> List[CheckResult]:
        fmt = _format_for(ctx)
        api = load_sft_api(ctx.repo_root)
        if api is None:
            return [
                fail(
                    "primus_sft_schema_loaded",
                    f"could not load primus/backends/megatron/sft/{{schema,formatters}}.py from {ctx.repo_root}",
                    severity="warn",
                )
            ]
        results = [ok("primus_sft_schema_loaded", f"loaded from {api['root']}", severity="info")]
        if not _format_defined(api, fmt):
            return results + [fail("conversation_format_defined", _undefined_format_detail(api, fmt))]
        results.append(
            ok("conversation_format_defined", f"'{fmt}' is registered in create_formatter", severity="info")
        )
        problems = fit_problems(api, ctx.normalized, fmt)
        results.append(
            fail("conversation_format_fits", _misfit_detail(api, fmt, problems))
            if problems
            else ok(
                "conversation_format_fits",
                f"'{fmt}' represents every sample of this dataset",
                severity="info",
            )
        )

        good, total, reasons = _native_pass(api, ctx.rows, fmt)
        frac = good / max(total, 1)
        if frac >= NATIVE_PASS_FRACTION:
            results.append(
                ok("native_schema_compat", f"{good}/{total} raw rows already parse with format '{fmt}'")
            )
        else:
            results.append(
                fail(
                    "native_schema_compat",
                    f"only {good}/{total} raw rows parse natively ({reasons}); the dataset needs "
                    "a materialized canonical copy or an alias in SFTSample.from_mapping",
                    severity="warn",
                )
            )

        good, total, reasons = _native_pass(api, ctx.normalized, fmt)
        results.append(
            ok("materialized_native_compat", f"{good}/{total} canonical samples parse with format '{fmt}'")
            if good / max(total, 1) >= NATIVE_PASS_FRACTION
            else fail("materialized_native_compat", f"canonical samples fail Primus' SFT schema: {reasons}")
        )

        formatter = api["create_formatter"](fmt)
        fracs = []
        for s in ctx.normalized:
            f = formatter.format_sample(api["SFTSample"].from_mapping(s))
            spans = f.supervised_char_spans
            fracs.append(sum(sp.end - sp.start for sp in spans) / max(len(f.text), 1))
        problems = [p for p in (_mask_problem(api, formatter, s) for s in ctx.normalized) if p]
        results.append(
            ok(
                "loss_mask_correct",
                f"{len(ctx.normalized) - len(problems)}/{len(ctx.normalized)} samples supervise only the response",
            )
            if len(problems) <= (1 - NATIVE_PASS_FRACTION) * max(len(ctx.normalized), 1)
            else fail(
                "loss_mask_correct",
                f"{len(problems)}/{len(ctx.normalized)} samples have a wrong loss mask "
                f"({'; '.join(sorted(set(problems)))}); fix the formatter's supervised segments",
            )
        )
        mean = sum(fracs) / max(len(fracs), 1)
        results.append(
            ok(
                "loss_mask_supervision",
                f"{100 * mean:.0f}% of rendered characters are supervised (mean)",
                severity="info",
            )
            if fracs and min(fracs) > 0
            else fail(
                "loss_mask_supervision", "some samples have an empty supervised span (zero loss tokens)"
            )
        )
        results += token_length_checks(
            _rendered_texts(api, ctx.normalized, fmt), ctx.tokenizer, ctx.seq_length, "rendered tokens"
        )
        return results

    # -------------------------------------------------------------- overrides
    def _materialize_reasons(self, ctx: Context) -> List[str]:
        reasons = []
        if ctx.stage is Stage.PRETRAIN:
            return reasons
        if ctx.mapping.config:
            reasons.append(
                f"dataset config '{ctx.mapping.config}' cannot be selected (SFTDataset calls load_dataset(name, split=...) with no config)"
            )
        if ctx.mapping.split != "train":
            reasons.append(
                f"split '{ctx.mapping.split}' is not 'train' (the regular SFT path hard-codes train/validation/test)"
            )
        api = load_sft_api(ctx.repo_root)
        if api is not None and _format_defined(api, _format_for(ctx)):
            good, total, _ = _native_pass(api, ctx.rows, _format_for(ctx))
            if good / max(total, 1) < NATIVE_PASS_FRACTION:
                reasons.append("raw columns are not understood by SFTSample.from_mapping")
        return reasons

    def _overrides(self, ctx: Context) -> tuple[Dict[str, Any], List[str]]:
        notes: List[str] = []
        materialized = bool(self._materialize_reasons(ctx))
        texts_for_len = pretrain_texts(ctx) if ctx.stage is Stage.PRETRAIN else self._rendered(ctx)
        seq = suggest_seq_length(ctx, texts_for_len) or ctx.seq_length
        overrides: Dict[str, Any] = {}
        if ctx.tokenizer_name:
            overrides.update({"hf_path": ctx.tokenizer_name, "tokenizer_model": ctx.tokenizer_name})

        if ctx.stage is Stage.PRETRAIN:
            prefix = f"./data/{ctx.slug}/{ctx.slug}_text_document"
            overrides.update(
                {
                    "mock_data": False,
                    "data_path": prefix,
                    "split": "99,1,0",
                    "tokenizer_type": "HuggingFaceTokenizer",
                    "seq_length": seq,
                }
            )
            return overrides, notes

        fmt = _format_for(ctx)
        if materialized or ctx.materialized_path:
            name = ctx.materialized_path or f"./data/{ctx.slug}/{ctx.slug}.{ctx.mapping.split}.jsonl"
        else:
            name = ctx.dataset
        overrides.update(
            {
                "stage": "sft",
                "sft_dataset_name": name,
                "sft_conversation_format": fmt,
                "seq_length": seq,
            }
        )
        med = median_tokens(ctx, self._rendered(ctx))
        if med is not None and med < seq / PACKING_MEDIAN_RATIO:
            overrides["enable_packed_sequences"] = True
            overrides["use_packed_attention"] = False
            notes.append(
                f"median sample is ~{med:.0f} tokens vs seq_length={seq}: packing enabled. "
                "use_packed_attention stays false (thd attention is not usable on ROCm/aiter yet - see sft_trainer.yaml)."
            )
        if ctx.stage is Stage.LORA:
            overrides["lora"] = {"enabled": True, "dim": 32, "alpha": 32}
        return overrides, notes

    def _rendered(self, ctx: Context) -> List[str]:
        api = load_sft_api(ctx.repo_root)
        if api is None or not _format_defined(api, _format_for(ctx)):
            return []
        return _rendered_texts(api, ctx.normalized, _format_for(ctx))

    # --------------------------------------------------------- recommendation
    def recommend(self, ctx: Context, files: List[RepoFile], checks: List[CheckResult]) -> Recommendation:
        if ctx.stage is Stage.PRETRAIN:
            return self._recommend_pretrain(ctx, files)

        reasons = self._materialize_reasons(ctx)
        needs_mat = bool(reasons)
        overrides, notes = self._overrides(ctx)
        fmt = overrides["sft_conversation_format"]
        stage_name = "LoRA" if ctx.stage is Stage.LORA else "full SFT"
        commands = [
            f"primus-cli direct -- train posttrain --config examples/megatron/configs/dataset_agent/{ctx.slug}_{ctx.stage.value}.yaml"
        ]
        warnings: List[str] = []
        if needs_mat:
            warnings.append("Needs a materialized copy: " + "; ".join(reasons))
            commands.insert(
                0,
                agent_command(
                    ctx, "megatron", "--materialize", f"--materialize-out {overrides['sft_dataset_name']}"
                ),
            )
            warnings.append(
                "Local jsonl files are used for train AND validation/test as-is (SFTDataset ignores `split` for local files); "
                "hold out a separate eval file or disable eval."
            )
        if ctx.mapping.chat_style == "sharegpt":
            notes.append(
                "ShareGPT turns (from/value) are converted to OpenAI messages in the materialized copy."
            )
        notes.append(
            f"Format '{fmt}' maps {ctx.canonical.value} data; supervision is on assistant/response spans only."
        )
        upstream = load_sft_api(Path(ctx.options.get("upstream_root") or ctx.repo_root))
        if upstream is not None and fmt not in upstream["supported_formats"]:
            notes.append(
                f"Format '{fmt}' is NEW: it did not exist in Primus and is defined in "
                "primus/backends/megatron/sft/formatters.py on the agent's branch (review that diff)."
            )
        if ctx.stage is Stage.LORA:
            notes.append(
                "LoRA: lora.dim/alpha default to 32/32 (as in sft_trainer.yaml); tune dim for capacity vs memory."
            )
        return Recommendation(
            backend=self.name,
            stage=ctx.stage,
            supported=True,
            summary=f"Megatron {stage_name} with sft_conversation_format='{fmt}'"
            + (" on a materialized jsonl" if needs_mat else " directly from the dataset"),
            overlay=yaml_overlay(files),
            commands=commands,
            warnings=warnings,
            notes=notes,
            files=files,
            needs_materialize=needs_mat,
        )

    def _recommend_pretrain(self, ctx: Context, files: List[RepoFile]) -> Recommendation:
        overrides, notes = self._overrides(ctx)
        tok = ctx.tokenizer_name or "<hf-tokenizer-id-matching-your-model>"
        prefix = overrides["data_path"].removesuffix("_text_document")
        jsonl = f"./data/{ctx.slug}/{ctx.slug}.{ctx.mapping.split}.jsonl"
        warnings = [
            "The tokenizer used for preprocessing MUST be the tokenizer of the model you train "
            "(tokenizer_model / hf_path in the config).",
        ]
        if ctx.canonical is not CanonicalType.TEXT:
            warnings.append(
                "Dataset is not raw text; it is flattened to plain text for pretraining (unusual)."
            )
        notes.append(
            "data_path is the Megatron prefix without .bin/.idx; use train/valid/test_data_path to bypass `split`."
        )
        return Recommendation(
            backend=self.name,
            stage=ctx.stage,
            supported=True,
            summary="Megatron pretrain on tokenized indexed data (mock_data off)",
            overlay=yaml_overlay(files),
            commands=preprocess_commands(ctx, jsonl, prefix, tok)
            + [
                f"primus-cli direct -- train pretrain --config examples/megatron/configs/dataset_agent/{ctx.slug}_pretrain.yaml"
            ],
            warnings=warnings,
            notes=notes,
            files=files,
            needs_materialize=True,
        )


def yaml_overlay(files: List[RepoFile]) -> Dict[str, Any]:
    import yaml

    for f in files:
        if f.path.endswith(".yaml"):
            return yaml.safe_load(f.content)
    return {}
