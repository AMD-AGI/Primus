###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Step 2 - deterministic schema inference (raw columns -> canonical ``SchemaMapping``).

Heuristics cover the common public layouts (alpaca, OpenAI messages, ShareGPT,
SQuAD-style QA, raw text). Anything ambiguous gets a low ``confidence`` so the
LLM layer (or the user, via ``--mapping``) can decide instead of us guessing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from primus.agents.dataset_agent import runtime
from primus.agents.dataset_agent.canonical import CanonicalType, SchemaMapping, Stage
from primus.agents.dataset_agent.profile import DatasetProfile

CHAT_COLUMNS = ("messages", "conversations", "conversation", "chat", "dialog", "dialogue", "turns")
INSTRUCTION_COLUMNS = ("instruction", "prompt", "question", "query", "problem", "user_prompt", "human")
OUTPUT_COLUMNS = ("output", "response", "answer", "completion", "solution", "assistant", "gpt", "target")
CONTEXT_COLUMNS = ("input", "context")
SYSTEM_COLUMNS = ("system", "system_prompt")
TEXT_COLUMNS = ("text", "content", "raw_content", "document", "body", "contents", "article", "passage")

# (instruction column, output column) pairs that are unambiguous conventions.
KNOWN_PAIRS = {
    ("instruction", "output"),
    ("instruction", "response"),
    ("prompt", "response"),
    ("prompt", "completion"),
    ("question", "answer"),
    ("question", "answers"),
    ("query", "response"),
    ("problem", "solution"),
}
MIN_TYPE_COVERAGE = 0.9
MIN_NONBLANK_TEXT = 0.2  # raw text columns may contain many blank rows; they are skipped later


def _values(rows: Sequence[Dict[str, Any]], path: str) -> List[Any]:
    return [runtime.get_path(r, path) for r in rows]


def _str_coverage(rows: Sequence[Dict[str, Any]], path: str) -> float:
    vals = _values(rows, path)
    return sum(isinstance(v, str) and bool(v.strip()) for v in vals) / max(len(vals), 1)


def _str_fraction(rows: Sequence[Dict[str, Any]], path: str) -> Tuple[float, float]:
    """(fraction that are strings, fraction that are non-blank strings)."""
    vals = _values(rows, path)
    n = max(len(vals), 1)
    return (
        sum(isinstance(v, str) for v in vals) / n,
        sum(isinstance(v, str) and bool(v.strip()) for v in vals) / n,
    )


def _present(columns: Dict[str, str], names: Sequence[str]) -> List[str]:
    return [n for n in names if n in columns]


def _resolve_output_path(rows: Sequence[Dict[str, Any]], column: str) -> Optional[str]:
    """``answers`` may be a str, ``{"text": [...]}`` (SQuAD) or a list of str."""
    if _str_coverage(rows, column) >= MIN_TYPE_COVERAGE:
        return column
    for candidate in (f"{column}.text.0", f"{column}.0"):
        if _str_coverage(rows, candidate) >= MIN_TYPE_COVERAGE:
            return candidate
    return None


def _chat_candidates(profile: DatasetProfile) -> List[SchemaMapping]:
    out = []
    for column in profile.columns:
        sample_values = [v for v in _values(profile.rows, column) if v is not None]
        if not sample_values or not all(
            isinstance(v, list) and v and isinstance(v[0], dict) for v in sample_values
        ):
            continue
        first_keys = set(sample_values[0][0].keys())
        if {"role", "content"} <= first_keys:
            style = "openai"
        elif {"from", "value"} <= first_keys:
            style = "sharegpt"
        else:
            continue
        rows = [runtime.normalize_messages(v, style) for v in sample_values]
        has_roles = sum(
            bool(r) and {"user", "assistant"} <= {m["role"] for m in r} for r in rows if r is not None
        ) / max(len(rows), 1)
        if has_roles < MIN_TYPE_COVERAGE:
            continue
        named = column in CHAT_COLUMNS
        out.append(
            SchemaMapping(
                dataset=profile.dataset,
                canonical=CanonicalType.CHAT,
                fields={"messages": column},
                chat_style=style,
                config=profile.config,
                split=profile.split,
                confidence=0.95 if named else 0.75,
                rationale=f"column '{column}' holds {style}-style turns with user and assistant roles",
            )
        )
    return out


def _instruction_candidates(profile: DatasetProfile) -> List[SchemaMapping]:
    cols = profile.columns
    instr_cols = _present(cols, INSTRUCTION_COLUMNS)
    out_cols = _present(cols, OUTPUT_COLUMNS + ("answers",))
    ctx_cols = _present(cols, CONTEXT_COLUMNS)
    sys_cols = _present(cols, SYSTEM_COLUMNS)

    instruction = instr_cols[0] if instr_cols else None
    context = None
    if instruction is None and "input" in cols:
        instruction = "input"  # (input, output) datasets: the input *is* the prompt
    if instruction is None or not out_cols:
        return []
    ctx_cols = [c for c in ctx_cols if c != instruction]
    if ctx_cols:
        context = ctx_cols[0]

    output_path = _resolve_output_path(profile.rows, out_cols[0])
    if output_path is None or _str_coverage(profile.rows, instruction) < MIN_TYPE_COVERAGE:
        return []

    fields = {"instruction": instruction, "output": output_path}
    if context and _str_coverage(profile.rows, context) > 0:
        fields["input"] = context
    if sys_cols:
        fields["system"] = sys_cols[0]

    confidence = 0.95 if (instruction, out_cols[0]) in KNOWN_PAIRS else 0.7
    notes = [f"instruction='{instruction}', output='{output_path}'"]
    ambiguous = []
    if len(instr_cols) > 1:
        ambiguous.append(f"multiple prompt-like columns {instr_cols}")
    if len([c for c in out_cols if c != "answers"]) > 1:
        ambiguous.append(f"multiple output-like columns {out_cols}")
    if ambiguous:
        confidence = min(confidence, 0.55)
        notes.append("ambiguous: " + "; ".join(ambiguous))
    return [
        SchemaMapping(
            dataset=profile.dataset,
            canonical=CanonicalType.INSTRUCTION,
            fields=fields,
            config=profile.config,
            split=profile.split,
            confidence=confidence,
            rationale="; ".join(notes),
        )
    ]


def _preference_candidates(profile: DatasetProfile) -> List[SchemaMapping]:
    """Preference data (chosen/rejected): usable for SFT via the ``chosen`` side only."""
    cols = profile.columns
    if "chosen" not in cols or "rejected" not in cols:
        return []
    chosen_vals = [v for v in _values(profile.rows, "chosen") if v is not None]
    if chosen_vals and all(isinstance(v, list) for v in chosen_vals):
        style = "openai"
        return [
            SchemaMapping(
                dataset=profile.dataset,
                canonical=CanonicalType.CHAT,
                fields={"messages": "chosen"},
                chat_style=style,
                config=profile.config,
                split=profile.split,
                confidence=0.5,
                rationale="preference dataset: using only the 'chosen' conversation (rejected is ignored)",
            )
        ]
    prompt = next((c for c in ("prompt", "question", "instruction") if c in cols), None)
    if prompt and _str_coverage(profile.rows, "chosen") >= MIN_TYPE_COVERAGE:
        return [
            SchemaMapping(
                dataset=profile.dataset,
                canonical=CanonicalType.INSTRUCTION,
                fields={"instruction": prompt, "output": "chosen"},
                config=profile.config,
                split=profile.split,
                confidence=0.5,
                rationale="preference dataset: using 'chosen' as the response (rejected is ignored)",
            )
        ]
    return []


def _text_candidates(profile: DatasetProfile) -> List[SchemaMapping]:
    out = []
    for column in _present(profile.columns, TEXT_COLUMNS):
        # Raw corpora (e.g. wikitext) contain many blank lines: require strings, tolerate blanks.
        is_str, non_blank = _str_fraction(profile.rows, column)
        if is_str < MIN_TYPE_COVERAGE or non_blank < MIN_NONBLANK_TEXT:
            continue
        out.append(
            SchemaMapping(
                dataset=profile.dataset,
                canonical=CanonicalType.TEXT,
                fields={"text": column},
                config=profile.config,
                split=profile.split,
                confidence=0.9 if column == "text" else 0.7,
                rationale=f"string column '{column}' looks like raw text",
            )
        )
    return out[:1] if out else []


def infer_candidates(profile: DatasetProfile) -> List[SchemaMapping]:
    """All plausible canonical mappings, best first."""
    candidates = (
        _chat_candidates(profile)
        + _instruction_candidates(profile)
        + _preference_candidates(profile)
        + _text_candidates(profile)
    )
    return sorted(candidates, key=lambda m: m.confidence, reverse=True)


def choose_mapping(
    candidates: Sequence[SchemaMapping], stage: Stage
) -> Tuple[Optional[SchemaMapping], List[SchemaMapping]]:
    """Pick the mapping that best serves ``stage``; the rest are returned as alternatives."""
    ranked = sorted(candidates, key=lambda m: m.confidence, reverse=True)  # best first
    if stage is Stage.PRETRAIN:
        # Raw text is the native pretraining shape; chat/instruction data gets flattened.
        ranked = [m for m in ranked if m.canonical is CanonicalType.TEXT] + [
            m for m in ranked if m.canonical is not CanonicalType.TEXT
        ]
    else:
        # SFT / LoRA need turns or prompt/response pairs; raw text cannot be supervised.
        ranked = [m for m in ranked if m.canonical is not CanonicalType.TEXT]
    if not ranked:
        return None, list(candidates)
    best = ranked[0]
    if stage is Stage.PRETRAIN and best.canonical is not CanonicalType.TEXT:
        best = SchemaMapping.from_dict({**best.to_dict(), "confidence": best.confidence * 0.8})
        best.rationale += " (flattened to text for pretraining)"
    return best, [m for m in candidates if m is not best]
