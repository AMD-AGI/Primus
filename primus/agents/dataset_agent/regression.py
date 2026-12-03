###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Backward-compatibility gate for LLM edits to existing Megatron SFT code.

The LLM may teach ``SFTSample.from_mapping`` (``primus/backends/megatron/sft/schema.py``) a new
column layout, but it must not change how any layout Primus already understands is parsed or
formatted. This replays a fixed corpus of those layouts through the *base* commit's code and the
*branch's* code and requires byte-identical results. It is enforced in code (``pipeline._apply``),
not left to the prompt.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from primus.agents.dataset_agent import gitops
from primus.agents.dataset_agent.checks import CheckResult
from primus.agents.dataset_agent.gitops import CORE_EDITABLE
from primus.agents.dataset_agent.primus_sft import load_sft_api

# One row per layout documented in SFTSample.from_mapping, plus edge cases (missing/None fields,
# precedence between aliases, multi-turn). Extend this when Primus learns a new native layout.
CORPUS: List[Dict[str, Any]] = [
    {"instruction": "Add 2 and 3", "input": "", "output": "5"},  # alpaca
    {"instruction": "Translate", "input": "hello", "output": "hola", "system": "You translate."},
    {"prompt": "Say hi", "response": "hi"},
    {"question": "Capital of France?", "answer": "Paris"},
    {"instruction": "A", "prompt": "B", "question": "C", "response": "R", "output": "O", "answer": "N"},
    {"question": "Who?", "context": "Ann did it.", "answers": {"text": ["Ann"], "answer_start": [0]}},
    {"question": "Who?", "context": "ctx", "answers": {"text": [], "answer_start": []}},
    {"question": "Who?", "answers": ["x", "y"]},
    {"instruction": None, "output": None},
    {"instruction": 7, "output": 8.5, "input": None},
    {
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "U2"},
            {"role": "assistant", "content": "A2"},
        ]
    },
    {"messages": []},
    {"messages": "not a list", "instruction": "x", "output": "y"},
    {},
]


def _digest(api: Dict[str, Any], formats: Tuple[str, ...]) -> List[Tuple[Any, ...]]:
    out: List[Tuple[Any, ...]] = []
    for row in CORPUS:
        try:
            sample = api["SFTSample"].from_mapping(row)
            entry: List[Any] = [repr(sample)]
            for fmt in formats:
                try:
                    formatted = api["create_formatter"](fmt).format_sample(sample)
                    spans = tuple((sp.start, sp.end) for sp in formatted.supervised_char_spans)
                    entry.append((formatted.text, spans))  # plain tuples: classes differ per loaded module
                except Exception as exc:  # a formatter refusing a sample is behaviour too
                    entry.append(("error", type(exc).__name__))
        except Exception as exc:
            entry = ["error", type(exc).__name__]
        out.append(tuple(entry))
    return out


def core_files_changed(session: gitops.BranchSession) -> List[str]:
    changed = set(gitops.changed_paths(session))
    return [p for p in CORE_EDITABLE if p in changed]


def check_sft_backward_compat(session: gitops.BranchSession) -> Optional[CheckResult]:
    """``None`` when no core file changed; otherwise a blocking pass/fail result."""
    changed = core_files_changed(session)
    if not changed:
        return None
    name = "sft_backward_compat"
    with tempfile.TemporaryDirectory(prefix="dsagent-base-") as tmp:
        base_dir = Path(tmp) / "primus" / "backends" / "megatron" / "sft"
        base_dir.mkdir(parents=True)
        for rel in CORE_EDITABLE:
            content = gitops.base_file(session, rel)
            if content is None:
                return CheckResult(
                    name, False, f"cannot read {rel} at base commit {session.base_sha[:9]}", "error"
                )
            (Path(tmp) / rel).write_text(content, encoding="utf-8")
        base_api = load_sft_api(Path(tmp))
        branch_api = load_sft_api(session.work_root)
    if base_api is None:
        return CheckResult(name, False, "base Megatron SFT schema could not be loaded", "error")
    if branch_api is None:
        return CheckResult(
            name,
            False,
            f"edited {', '.join(changed)} no longer imports/loads (syntax or import error)",
            "error",
        )
    # Every format the BASE commit supports must still exist and behave identically. Formats the branch
    # adds are not replayed here (they have nothing to be compatible with); loss_mask_correct covers them.
    formats = tuple(base_api["supported_formats"])
    before, after = _digest(base_api, formats), _digest(branch_api, formats)
    bad = [i for i, (b, a) in enumerate(zip(before, after)) if b != a]
    if bad:
        shown = "; ".join(f"corpus[{i}]={CORPUS[i]!r}" for i in bad[:3])
        return CheckResult(
            name,
            False,
            f"the edit changes how {len(bad)}/{len(CORPUS)} existing layouts parse/format: {shown}. "
            "Changes must be additive: keep every existing branch of from_mapping unchanged.",
            "error",
        )
    return CheckResult(
        name,
        True,
        f"{len(CORPUS)} existing layouts x {len(formats)} existing formats parse and format identically after editing "
        + ", ".join(changed),
        "info",
    )


EXISTING_SFT_TESTS = (
    "tests/unit_tests/backends/megatron/test_sft_abstractions.py",
    "tests/unit_tests/backends/megatron/test_sft_dataset_offline.py",
)


def run_existing_sft_tests(session: gitops.BranchSession) -> Optional[CheckResult]:
    """Run Primus' own SFT unit tests on the branch when the environment can (torch importable).

    Returns ``None`` when it cannot (e.g. the lightweight venv): the report then says they were not run.
    Inside a Primus Docker image with torch/Megatron this turns on automatically.
    """
    if importlib.util.find_spec("torch") is None:
        return None
    tests = [t for t in EXISTING_SFT_TESTS if (session.work_root / t).is_file()]
    if not tests:
        return None
    env = {**os.environ, "PYTHONPATH": str(session.work_root)}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=str(session.work_root),
        capture_output=True,
        text=True,
        env=env,
    )
    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-6:])
    return CheckResult(
        "existing_sft_tests",
        proc.returncode == 0,
        f"{' '.join(tests)}: {'passed' if proc.returncode == 0 else 'FAILED'}\n{tail}",
        "error",
    )
