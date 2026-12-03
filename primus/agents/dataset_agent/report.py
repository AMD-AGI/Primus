###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Step 5 - human-readable recommendation (markdown) for a pipeline result."""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import yaml

from primus.agents.dataset_agent.checks import CheckResult, summarize

if TYPE_CHECKING:  # pragma: no cover
    from primus.agents.dataset_agent.pipeline import RunResult


def _check_rows(checks: List[CheckResult]) -> str:
    icon = {True: "PASS", False: "FAIL"}
    rows = ["| check | result | detail |", "|---|---|---|"]
    for c in checks:
        status = icon[c.passed] if c.passed or c.severity == "error" else "WARN"
        rows.append(f"| `{c.name}` | {status} | {c.detail.replace('|', '/')} |")
    return "\n".join(rows)


def render_markdown(result: "RunResult") -> str:
    rec, m, p = result.recommendation, result.mapping, result.profile
    lines: List[str] = [
        f"# {result.dataset} -> {rec.backend} / {rec.stage.value}",
        "",
        f"**{rec.summary}**",
        "",
        f"- dataset: `{result.dataset}`"
        + (f" (config `{m.config}`)" if m.config else "")
        + f", split `{m.split}`",
        f"- schema: **{m.canonical.value}** (confidence {m.confidence:.2f}, source: {m.source}) - {m.rationale}",
        "- field mapping: " + ", ".join(f"`{k}` <- `{v}`" for k, v in m.fields.items()),
    ]
    if p is not None:
        meta = [f"license: {p.license or 'unknown'}"]
        if p.num_rows:
            meta.append(f"~{p.num_rows:,} rows")
        if p.gated:
            meta.append("GATED")
        lines.append("- " + ", ".join(meta))
    if not rec.supported:
        lines += [
            "",
            "## Not supported",
            "",
            *[f"- {w}" for w in rec.warnings],
            *[f"- {n}" for n in rec.notes],
        ]
        return "\n".join(lines) + "\n"

    s = summarize(result.checks)
    lines += [
        "",
        f"## Validation: {s['passed']}/{s['total']} checks passed, {s['blocking_failures']} blocking, {s['warnings']} warnings",
        "",
        _check_rows(result.checks),
    ]
    if result.test_report:
        lines += [
            "",
            f"Generated unit test: `{result.test_report.get('path')}` -> **{result.test_report.get('status')}**",
        ]
    lines += ["", "## How to use it", ""]
    if rec.commands:
        lines += ["```bash", *rec.commands, "```", ""]
    if rec.overlay:
        lines += [
            "Experiment config (`overlay.yaml`):",
            "",
            "```yaml",
            yaml.safe_dump(rec.overlay, sort_keys=False).rstrip(),
            "```",
            "",
        ]
    if rec.warnings:
        lines += ["## Watch out", "", *[f"- {w}" for w in rec.warnings], ""]
    if rec.notes:
        lines += ["## Notes", "", *[f"- {n}" for n in rec.notes], ""]
    if rec.files:
        lines += [
            "## Files added to Primus",
            "",
            *[f"- `{f.path}` - {f.description}" for f in rec.files if f.content or f.description],
            "",
        ]
    if result.session is not None:
        lines += ["## Git", "", "```", result.session.describe(), "```", ""]
    elif result.apply_skipped:
        lines += ["## Git", "", f"No branch was created: {result.apply_skipped}", ""]
    return "\n".join(lines).rstrip() + "\n"
