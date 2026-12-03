###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Step 4 - deterministic, backend-agnostic validation of a schema mapping.

Every check is a fixed template (no LLM-written test code) so results are
reproducible. The same checks run inside the agent *and* inside the pytest file
the agent writes next to the fixture, so CI re-verifies offline.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from primus.agents.dataset_agent import runtime
from primus.agents.dataset_agent.canonical import (
    CanonicalType,
    SchemaMapping,
    normalize,
    normalize_rows,
)

MIN_ROWS_ERROR = 1
MIN_ROWS_WARN = 20
FIELD_COVERAGE = 0.95  # fraction of rows where every mapped field resolves
VALID_FRACTION = 0.98  # fraction of normalized samples that must be well-formed
VALID_ROLES = {"system", "user", "assistant", "tool"}


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    severity: str = "error"  # "error" fails the run, "warn" is reported, "info" is data

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def blocking(self) -> bool:
        return self.severity == "error" and not self.passed


def ok(name: str, detail: str = "", severity: str = "error") -> CheckResult:
    return CheckResult(name, True, detail, severity)


def fail(name: str, detail: str, severity: str = "error") -> CheckResult:
    return CheckResult(name, False, detail, severity)


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return float(ordered[idx])


def _sample_valid(sample: Optional[Dict[str, Any]], canonical: CanonicalType) -> Optional[str]:
    """Return ``None`` if the canonical sample is well-formed, else a reason."""
    if sample is None:
        return "required field missing"
    if canonical is CanonicalType.TEXT:
        return None if sample["text"].strip() else "empty text"
    if canonical is CanonicalType.INSTRUCTION:
        if not sample["instruction"].strip():
            return "empty instruction"
        if not sample["output"].strip():
            return "empty output"
        return None
    messages = sample["messages"]
    roles = [m["role"] for m in messages]
    if not messages:
        return "no messages"
    if any(r not in VALID_ROLES for r in roles):
        return f"unknown role in {sorted(set(roles) - VALID_ROLES)}"
    if "user" not in roles or "assistant" not in roles:
        return "needs at least one user and one assistant turn"
    if roles[-1] != "assistant":
        return "conversation does not end with an assistant turn"
    if any(not m["content"].strip() for m in messages if m["role"] in ("user", "assistant")):
        return "empty user/assistant content"
    return None


def generic_checks(rows: List[Dict[str, Any]], mapping: SchemaMapping) -> List[CheckResult]:
    results: List[CheckResult] = []
    n = len(rows)

    if n < MIN_ROWS_ERROR:
        return [fail("rows_loaded", "no rows to validate")]
    results.append(
        ok("rows_loaded", f"{n} rows")
        if n >= MIN_ROWS_WARN
        else fail("rows_loaded", f"only {n} rows sampled (< {MIN_ROWS_WARN})", severity="warn")
    )

    # 1. Every mapped path resolves.
    missing: Dict[str, int] = {}
    for row in rows:
        for fname, path in mapping.fields.items():
            if runtime.get_path(row, path) is None:
                missing[fname] = missing.get(fname, 0) + 1
    required = [f for f in mapping.fields if f in ("text", "instruction", "output", "messages")]
    worst = max((missing.get(f, 0) for f in required), default=0) / n
    if worst > 1 - FIELD_COVERAGE:
        results.append(
            fail("mapped_fields_resolve", f"required fields missing (rows lacking each, of {n}): {missing}")
        )
    else:
        results.append(
            ok("mapped_fields_resolve", f"required fields resolve in {100 * (1 - worst):.1f}% of rows")
        )

    # 2. Normalized samples are well-formed.
    normalized = normalize_rows(rows, mapping)
    if mapping.canonical is CanonicalType.TEXT:
        # Raw corpora legitimately contain blank rows; they are dropped, not treated as errors.
        blank = sum(s is not None and not s["text"].strip() for s in normalized)
        if blank:
            frac_blank = blank / n
            results.append(
                ok("blank_rows", f"{blank}/{n} rows are blank and will be skipped", severity="info")
                if frac_blank <= 0.5
                else fail(
                    "blank_rows", f"{100 * frac_blank:.0f}% of rows are blank (skipped)", severity="warn"
                )
            )
        normalized = [s for s in normalized if s is None or s["text"].strip()]
        n = max(len(normalized), 1)
    reasons: Dict[str, int] = {}
    for sample in normalized:
        reason = _sample_valid(sample, mapping.canonical)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
    bad = sum(reasons.values())
    frac = 1 - bad / n
    results.append(
        ok("canonical_samples_valid", f"{100 * frac:.1f}% of {n} samples valid")
        if frac >= VALID_FRACTION
        else fail("canonical_samples_valid", f"{bad}/{n} invalid: {reasons}")
    )

    # 3. Determinism: normalizing twice gives identical bytes.
    def _digest(samples: List[Optional[Dict[str, Any]]]) -> str:
        if mapping.canonical is CanonicalType.TEXT:
            samples = [s for s in samples if s is None or s["text"].strip()]
        return hashlib.sha256(json.dumps(samples, sort_keys=True, default=str).encode()).hexdigest()

    h1, h2 = _digest(normalized), _digest(normalize_rows(rows, mapping))
    results.append(
        ok("deterministic", h1[:12]) if h1 == h2 else fail("deterministic", f"{h1[:12]} != {h2[:12]}")
    )

    # 4. Canonical output is a fixed point of the identity mapping (round-trip safety).
    identity = mapping.identity()
    good = [s for s in normalized if s is not None]
    again = [normalize(s, identity) for s in good]
    results.append(
        ok("canonical_roundtrip", "canonical samples survive a second normalization")
        if again == good
        else fail("canonical_roundtrip", "re-normalizing canonical samples changed them")
    )

    # 5. JSON round trip (what gets written to materialized jsonl).
    try:
        same = json.loads(json.dumps(good)) == good
    except (TypeError, ValueError):
        same = False
    results.append(
        ok("json_roundtrip") if same else fail("json_roundtrip", "canonical samples are not JSON-stable")
    )

    # 6. Suspiciously duplicated data is worth knowing about (info/warn only).
    keys = [json.dumps(s, sort_keys=True) for s in good]
    dup = 1 - len(set(keys)) / max(len(keys), 1)
    results.append(
        ok("duplicate_rate", f"{100 * dup:.1f}% duplicates in sample", severity="info")
        if dup < 0.2
        else fail("duplicate_rate", f"{100 * dup:.1f}% of sampled rows are duplicates", severity="warn")
    )
    return results


def token_length_checks(
    texts: Sequence[str], tokenizer: Any, seq_length: int, label: str = "tokens"
) -> List[CheckResult]:
    """Token-length statistics for the exact text the backend would train on."""
    if tokenizer is None or not texts:
        return []
    lengths: List[int] = []
    for text in texts:
        try:
            lengths.append(len(tokenizer.encode(text)))
        except Exception as exc:
            return [fail("tokenizer_encode", f"{type(exc).__name__}: {exc}", severity="warn")]
    over = sum(l > seq_length for l in lengths) / len(lengths)
    stats = (
        f"{label}: p50={percentile(lengths, .5):.0f} p95={percentile(lengths, .95):.0f} "
        f"max={max(lengths)} mean={statistics.fmean(lengths):.0f}; {100 * over:.1f}% exceed seq_length={seq_length}"
    )
    return [
        ok("tokenizer_encode", f"{len(lengths)} samples encoded", severity="info"),
        (
            ok("token_lengths", stats, severity="info")
            if over <= 0.2
            else fail(
                "token_lengths",
                stats + " -> consider a larger seq_length (samples are truncated)",
                severity="warn",
            )
        ),
    ]


def summarize(results: Sequence[CheckResult]) -> Dict[str, int]:
    return {
        "passed": sum(r.passed for r in results),
        "blocking_failures": sum(r.blocking for r in results),
        "warnings": sum((not r.passed) and r.severity == "warn" for r in results),
        "total": len(results),
    }
