###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Backend plugin contract.

A plugin knows three things about one Primus backend: which files to add to
Primus so the dataset works (``generated_files``), how to validate them
(``checks``), and how to use them (``recommend``). The agent core is
backend-agnostic: supporting a new backend means adding one plugin module and
registering it in ``backends/__init__.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from primus.agents.dataset_agent.canonical import (
    CanonicalType,
    SchemaMapping,
    Stage,
    iter_canonical,
    slugify,
)
from primus.agents.dataset_agent.checks import CheckResult
from primus.agents.dataset_agent.profile import DatasetProfile

SEQ_LENGTH_CHOICES = (512, 1024, 2048, 4096, 8192, 16384, 32768)


@dataclass
class RepoFile:
    """A file the agent wants to add to Primus (written only on a git branch)."""

    path: str  # relative to the repo root
    content: str
    description: str = ""
    only_if_missing: bool = False  # e.g. package ``__init__.py`` files


@dataclass
class Context:
    dataset: str
    mapping: SchemaMapping
    rows: List[Dict[str, Any]]
    stage: Stage
    repo_root: Path
    profile: Optional[DatasetProfile] = None
    seq_length: int = 4096
    tokenizer: Any = None  # a transformers tokenizer, or None
    tokenizer_name: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)
    materialized_path: Optional[str] = None  # canonical jsonl written by --materialize

    @property
    def slug(self) -> str:
        return slugify(self.dataset)

    @property
    def module_name(self) -> str:
        """Importable module/package name for generated code (never starts with a digit)."""
        return f"ds_{self.slug}"

    @property
    def normalized(self) -> List[Dict[str, Any]]:
        if not hasattr(self, "_normalized"):
            self._normalized = list(iter_canonical(self.rows, self.mapping))
        return self._normalized

    @property
    def canonical(self) -> CanonicalType:
        return self.mapping.canonical

    def read_repo_file(self, rel: str) -> Optional[str]:
        """Return the committed version of a file in the target repo, if present."""
        path = Path(self.repo_root) / rel
        return path.read_text(encoding="utf-8") if path.is_file() else None


@dataclass
class Recommendation:
    backend: str
    stage: Stage
    supported: bool
    summary: str
    overlay: Dict[str, Any] = field(default_factory=dict)  # Primus experiment YAML
    commands: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    files: List[RepoFile] = field(default_factory=list)
    needs_materialize: bool = False


class BackendPlugin(ABC):
    name: str = ""
    stages: Sequence[Stage] = ()

    def supports(self, stage: Stage) -> bool:
        return stage in self.stages

    def compatible(self, ctx: Context) -> Optional[Tuple[str, str]]:
        """Return ``(reason, alternative)`` when this backend cannot serve ``ctx``, else ``None``.

        The pipeline then skips file generation and checks for the combination and reports the
        reason instead of producing misleading output.
        """
        if not self.supports(ctx.stage):
            return (
                f"The '{self.name}' backend has no {ctx.stage.value} path in Primus.",
                f"Backends supporting {ctx.stage.value}: see `--help` for --backend.",
            )
        if ctx.stage.is_posttrain and ctx.canonical is CanonicalType.TEXT:
            return (
                "This dataset only has raw text; SFT/LoRA needs prompt/response pairs or chat turns.",
                "Use --stage pretrain, or pick an instruction/chat dataset.",
            )
        return None

    @abstractmethod
    def generated_files(self, ctx: Context) -> List[RepoFile]:
        """Files to add to Primus for this dataset (may be empty)."""

    @abstractmethod
    def checks(self, ctx: Context, files: Dict[str, str]) -> List[CheckResult]:
        """Backend-specific validation. ``files`` maps repo path -> content under test."""

    @abstractmethod
    def recommend(self, ctx: Context, files: List[RepoFile], checks: List[CheckResult]) -> Recommendation:
        """Turn the validated state into usage guidance."""

    def unsupported(self, ctx: Context, reason: str, alternatives: str = "") -> Recommendation:
        notes = [alternatives] if alternatives else []
        return Recommendation(
            backend=self.name,
            stage=ctx.stage,
            supported=False,
            summary=reason,
            warnings=[reason],
            notes=notes,
        )


# ---------------------------------------------------------------- shared helpers


def pretrain_texts(ctx: Context) -> List[str]:
    """Flattened, non-blank documents (blank rows are skipped when building a pretraining corpus)."""
    from primus.agents.dataset_agent.canonical import flatten_to_text

    texts = (flatten_to_text(s, ctx.canonical) for s in ctx.normalized)
    return [t for t in texts if t.strip()]


def suggest_seq_length(ctx: Context, texts: Sequence[str]) -> Optional[int]:
    """Smallest standard length covering p95 of the tokenized texts (needs a tokenizer)."""
    if ctx.tokenizer is None or not texts:
        return None
    from primus.agents.dataset_agent.checks import percentile

    lengths = [len(ctx.tokenizer.encode(t)) for t in texts]
    p95 = percentile(lengths, 0.95)
    return next((c for c in SEQ_LENGTH_CHOICES if c >= p95), SEQ_LENGTH_CHOICES[-1])


def median_tokens(ctx: Context, texts: Sequence[str]) -> Optional[float]:
    if ctx.tokenizer is None or not texts:
        return None
    from primus.agents.dataset_agent.checks import percentile

    return percentile([len(ctx.tokenizer.encode(t)) for t in texts], 0.5)


def experiment_yaml(
    *,
    exp_name: str,
    module_key: str,
    framework: str,
    config: str,
    model: str,
    overrides: Dict[str, Any],
    header: Sequence[str] = (),
) -> Dict[str, Any]:
    """Primus experiment skeleton (same shape as ``examples/**/configs/**.yaml``)."""
    return {
        "work_group": "${PRIMUS_TEAM:amd}",
        "user_name": "${PRIMUS_USER:root}",
        "exp_name": "${PRIMUS_EXP_NAME:%s}" % exp_name,
        "workspace": "${PRIMUS_WORKSPACE:./output}",
        "modules": {
            module_key: {"framework": framework, "config": config, "model": model, "overrides": overrides}
        },
    }


def dump_yaml(data: Dict[str, Any], header: Sequence[str] = ()) -> str:
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=False, width=100)
    prefix = "".join(f"# {line}\n" for line in header)
    return prefix + body


def agent_command(ctx: Context, backend: str, *extra: str) -> str:
    """A reproducible invocation of this agent (carries --config/--split and the saved --mapping)."""
    parts = [
        "python -m primus.agents.dataset_agent",
        f"--dataset {ctx.dataset}",
        f"--backend {backend}",
        f"--stage {ctx.stage.value}",
    ]
    if ctx.mapping.config:
        parts.append(f"--config {ctx.mapping.config}")
    if ctx.mapping.split and ctx.mapping.split != "train":
        parts.append(f"--split {ctx.mapping.split}")
    if ctx.options.get("mapping_file"):
        parts.append(f"--mapping {ctx.options['mapping_file']}")
    return " ".join(parts + list(extra))


def preprocess_commands(ctx: Context, jsonl: str, prefix: str, tokenizer: str) -> List[str]:
    """Commands that turn a ``{"text": ...}`` jsonl into a Megatron indexed dataset."""
    return [
        '# 1) write a {"text": ...} jsonl (full split, streamed - no full download in RAM)',
        agent_command(ctx, "megatron", "--materialize", f"--materialize-out {jsonl}"),
        "# 2) tokenize into Megatron .bin/.idx (produces <prefix>_text_document.{bin,idx})",
        f"python third_party/Megatron-LM/tools/preprocess_data.py --input {jsonl} "
        f"--output-prefix {prefix} --tokenizer-type HuggingFaceTokenizer "
        f"--tokenizer-model {tokenizer} --json-keys text --append-eod --workers 16",
    ]
