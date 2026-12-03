###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The deterministic dataset-onboarding pipeline (no LLM required).

inspect -> infer schema -> (materialize) -> plan backend files -> validate -> unit test
-> write artifacts -> [--apply] create a local git branch, add files + tests, re-test, commit.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from primus.agents.dataset_agent import gitops
from primus.agents.dataset_agent.backends import BackendPlugin, get_plugin
from primus.agents.dataset_agent.backends.base import Context, Recommendation, RepoFile
from primus.agents.dataset_agent.canonical import (
    CanonicalType,
    SchemaMapping,
    Stage,
    flatten_to_text,
    iter_canonical,
    slugify,
)
from primus.agents.dataset_agent.checks import CheckResult, generic_checks, summarize
from primus.agents.dataset_agent.codegen import format_python
from primus.agents.dataset_agent.infer import choose_mapping, infer_candidates
from primus.agents.dataset_agent.primus_sft import default_repo_root
from primus.agents.dataset_agent.profile import DatasetProfile, iter_rows, load_profile
from primus.agents.dataset_agent.regression import (
    check_sft_backward_compat,
    run_existing_sft_tests,
)
from primus.agents.dataset_agent.report import render_markdown
from primus.agents.dataset_agent.testgen import build_test_files, test_basename

MIN_CONFIDENCE = 0.75


@dataclass
class RunConfig:
    dataset: str
    backend: str
    stage: Stage
    config: Optional[str] = None
    split: Optional[str] = None
    n_rows: int = 200
    seq_length: int = 4096
    tokenizer_name: Optional[str] = None
    out_dir: Optional[Path] = None
    repo_root: Optional[Path] = None
    mapping: Optional[SchemaMapping] = None  # user / LLM supplied override
    conversation_format: Optional[str] = None  # user-requested format (a mapping's own choice wins)
    min_confidence: float = MIN_CONFIDENCE
    materialize: bool = False
    materialize_out: Optional[Path] = None
    max_rows: Optional[int] = None
    apply: bool = False
    branch: Optional[str] = None
    git_mode: str = "worktree"
    commit: bool = True
    run_tests: bool = True
    options: Dict[str, Any] = field(default_factory=dict)
    session: Optional[gitops.BranchSession] = None  # reuse an already-open branch (LLM flows)
    keep_branch_edits: bool = False  # LLM flows: never overwrite generated files someone edited on the branch


@dataclass
class RunResult:
    dataset: str
    mapping: SchemaMapping
    alternatives: List[SchemaMapping]
    recommendation: Recommendation
    checks: List[CheckResult]
    profile: Optional[DatasetProfile]
    out_dir: Path
    test_report: Optional[Dict[str, Any]] = None
    session: Optional[gitops.BranchSession] = None
    apply_skipped: Optional[str] = None
    materialized: Optional[str] = None

    @property
    def blocking_failures(self) -> List[CheckResult]:
        return [c for c in self.checks if c.blocking]

    @property
    def ok(self) -> bool:
        tests_ok = not self.test_report or self.test_report.get("status") in ("passed", "skipped")
        return self.recommendation.supported and not self.blocking_failures and tests_ok

    @property
    def needs_review(self) -> bool:
        return self.mapping.confidence < MIN_CONFIDENCE and self.mapping.source == "heuristic"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "ok": self.ok,
            "mapping": self.mapping.to_dict(),
            "alternatives": [a.to_dict() for a in self.alternatives],
            "backend": self.recommendation.backend,
            "stage": self.recommendation.stage.value,
            "supported": self.recommendation.supported,
            "summary": self.recommendation.summary,
            "checks": [c.to_dict() for c in self.checks],
            "check_summary": summarize(self.checks),
            "test_report": self.test_report,
            "warnings": self.recommendation.warnings,
            "notes": self.recommendation.notes,
            "commands": self.recommendation.commands,
            "branch": self.session.branch if self.session else None,
            "worktree": str(self.session.work_root) if self.session else None,
            "commit": self.session.commit_sha if self.session else None,
            "apply_skipped": self.apply_skipped,
            "materialized": self.materialized,
        }


# --------------------------------------------------------------------------- helpers


def load_tokenizer(name: Optional[str]):
    if not name:
        return None, None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(name), None
    except Exception as exc:
        return None, f"Could not load tokenizer '{name}' ({type(exc).__name__}): token statistics skipped."


def materialize(
    dataset: str,
    mapping: SchemaMapping,
    stage: Stage,
    out_path: Path,
    max_rows: Optional[int] = None,
) -> int:
    """Stream the full split and write canonical jsonl (``{"text": ...}`` for pretrain)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for sample in iter_canonical(
            iter_rows(dataset, mapping.config, mapping.split, limit=max_rows), mapping
        ):
            if stage is Stage.PRETRAIN:
                sample = {"text": flatten_to_text(sample, mapping.canonical)}
                if not sample["text"].strip():
                    continue  # blank rows add nothing to a pretraining corpus
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_context(
    cfg: RunConfig, profile: DatasetProfile, mapping: SchemaMapping, tokenizer: Any, repo_root: Path
) -> Context:
    options = dict(cfg.options)
    options.setdefault("upstream_root", str(cfg.repo_root or default_repo_root()))
    if cfg.conversation_format:
        options["conversation_format"] = cfg.conversation_format  # the user's request; the plugin honours it
    return Context(
        dataset=cfg.dataset,
        mapping=mapping,
        rows=profile.rows,
        stage=cfg.stage,
        repo_root=repo_root,
        profile=profile,
        seq_length=cfg.seq_length,
        tokenizer=tokenizer,
        tokenizer_name=cfg.tokenizer_name,
        options=options,
    )


def plan(plugin: BackendPlugin, ctx: Context, prefer_committed: bool = False):
    """Return ``(files, checks, recommendation)`` for one backend/stage."""
    incompatible = plugin.compatible(ctx)
    base_checks = generic_checks(ctx.rows, ctx.mapping)
    if incompatible:
        reason, alternative = incompatible
        return [], base_checks, plugin.unsupported(ctx, reason, alternative)
    files = plugin.generated_files(ctx)
    for f in files:
        if f.path.endswith(".py"):
            f.content = format_python(f.content)  # match Primus' pre-commit so branches pass lint
    files_map: Dict[str, str] = {}
    for f in files:
        committed = ctx.read_repo_file(f.path) if prefer_committed else None
        files_map[f.path] = committed if committed is not None else f.content
    checks = base_checks + plugin.checks(ctx, files_map)
    return files, checks, plugin.recommend(ctx, files, checks)


REPO_ENV = "PRIMUS_DATASET_AGENT_REPO"


def run_pytest(
    test_path: Path, rootdir: Path, repo_on_path: Path, eval_repo: Optional[Path] = None
) -> Dict[str, Any]:
    """Run one generated test file in isolation (no conftest, no repo ini).

    ``eval_repo`` is the Primus tree the test should verify when the test file itself does not sit
    inside one (the pre-apply run in the output dir): the agent's branch worktree in the LLM flow,
    so a formatter/schema added on the branch is what gets tested, not the original checkout.
    """
    try:
        import pytest  # noqa: F401
    except ImportError:
        return {"status": "skipped", "path": str(test_path), "output": "pytest is not installed"}
    env = dict(os.environ)
    if eval_repo is not None:
        env[REPO_ENV] = str(eval_repo)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_on_path)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    with tempfile.TemporaryDirectory(prefix="dsagent-pytest-") as tmp:
        ini = Path(tmp) / "pytest.ini"  # isolate from the repo's pytest config / plugins
        ini.write_text("[pytest]\n", encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "--import-mode=importlib",
            "-c",
            str(ini),
            f"--rootdir={rootdir}",
            str(test_path),
        ]
        # cwd must NOT be the target tree: `python -m pytest` puts cwd first on sys.path, and a fresh
        # branch may not contain the agent package yet, so its own `primus/` would shadow ours.
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, env=env)
    text = (proc.stdout + proc.stderr).strip()
    tail = "\n".join(text.splitlines()[-15:])
    # A skipped test verified nothing, so only "N passed" with no skips/errors counts.
    verified = (
        proc.returncode == 0 and re.search(r"\d+ passed", text) and " skipped" not in text.splitlines()[-1]
    )
    return {"status": "passed" if verified else "failed", "path": str(test_path), "output": tail}


def _write_tree(root: Path, files: Iterable[RepoFile]) -> List[str]:
    written = []
    for f in files:
        target = root / f.path
        if f.only_if_missing and target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f.content, encoding="utf-8")
        written.append(f.path)
    return written


def evaluate_fixture(data_dir: Path, tests_dir: Optional[Path] = None) -> List[CheckResult]:
    """Offline entry point used by generated pytest files (no network, no tokenizer)."""
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(l)
        for l in (data_dir / "sample.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    repo_root = Path(os.environ[REPO_ENV]) if os.environ.get(REPO_ENV) else default_repo_root()
    probe = Path(tests_dir or data_dir).resolve()
    for parent in [probe, *probe.parents]:
        if (parent / "primus" / "backends").is_dir():
            repo_root = parent
            break
    ctx = Context(
        dataset=meta["dataset"],
        mapping=SchemaMapping.from_dict(meta["mapping"]),
        rows=rows,
        stage=Stage.parse(meta["stage"]),
        repo_root=repo_root,
        seq_length=meta.get("seq_length", 4096),
        options={**meta.get("options", {}), "upstream_root": str(default_repo_root())},
    )
    if meta.get("available_splits"):
        ctx.profile = DatasetProfile(
            dataset=ctx.dataset,
            config=ctx.mapping.config,
            split=ctx.mapping.split,
            source="fixture",
            rows=rows,
            available_splits=meta["available_splits"],
        )
    _, checks, _ = plan(get_plugin(meta["backend"]), ctx, prefer_committed=True)
    return checks


def default_out_dir(cfg: RunConfig) -> Path:
    return Path("output") / "dataset_agent" / slugify(cfg.dataset) / f"{cfg.backend}-{cfg.stage.value}"


# --------------------------------------------------------------------------- main entry


def run(cfg: RunConfig, profile: Optional[DatasetProfile] = None) -> RunResult:
    plugin = get_plugin(cfg.backend)
    cfg.backend = plugin.name
    out_dir = (Path(cfg.out_dir) if cfg.out_dir else default_out_dir(cfg)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source_root = Path(cfg.repo_root) if cfg.repo_root else default_repo_root()

    # 1. inspect
    profile = profile or load_profile(cfg.dataset, cfg.config, cfg.split, cfg.n_rows)

    # 2. infer (or accept) the schema mapping
    candidates = infer_candidates(profile)
    if cfg.mapping is not None:
        mapping, alternatives = cfg.mapping, candidates
    else:
        mapping, alternatives = choose_mapping(candidates, cfg.stage)
    if mapping is None:
        raise NoSchemaError(profile, candidates, cfg.stage)
    mapping.config, mapping.split = mapping.config or profile.config, mapping.split or profile.split
    if cfg.conversation_format and not mapping.conversation_format:
        mapping = dataclasses.replace(mapping, conversation_format=cfg.conversation_format)

    tokenizer, tok_note = load_tokenizer(cfg.tokenizer_name)
    ctx = build_context(cfg, profile, mapping, tokenizer, source_root)
    mapping_file = out_dir / "mapping.json"  # lets every recommended command reproduce this exact schema
    mapping_file.write_text(json.dumps(mapping.to_dict(), indent=2) + "\n", encoding="utf-8")
    ctx.options["mapping_file"] = str(mapping_file)

    # 3. optional: materialize the canonical copy (needed for pretrain preprocessing / schema gaps)
    materialized = None
    if cfg.materialize:
        target = (
            Path(cfg.materialize_out)
            if cfg.materialize_out
            else out_dir / "data" / f"{ctx.slug}.{mapping.split}.jsonl"
        )
        count = materialize(cfg.dataset, mapping, cfg.stage, target, cfg.max_rows)
        materialized = f"{target} ({count} rows)"
        ctx.materialized_path = str(target)

    # 4. plan files, validate, recommend
    files, checks, rec = plan(plugin, ctx)
    if tok_note:
        rec.notes.append(tok_note)
    rec.notes.extend(profile.notes)
    if not rec.supported:
        files = []

    result = RunResult(
        dataset=cfg.dataset,
        mapping=mapping,
        alternatives=alternatives,
        recommendation=rec,
        checks=checks,
        profile=profile,
        out_dir=out_dir,
        materialized=materialized,
    )

    # 5. unit tests (frozen fixture, offline) - written under out_dir and executed
    test_files: List[RepoFile] = []
    if rec.supported:
        test_files = build_test_files(ctx, plugin.name, "tests")
        _write_tree(out_dir, files + test_files)
        if cfg.run_tests:
            test_path = out_dir / "tests" / f"{test_basename(ctx)}.py"
            result.test_report = run_pytest(
                test_path, out_dir, source_root_for_agent(), eval_repo=source_root
            )
            # the tests resolve committed files from the repo they sit in; for out_dir there are none,
            # so they exercise the generated content. Real "committed" verification happens on --apply.

    # 6. apply: new local branch -> write -> re-test on the branch -> commit
    if cfg.apply:
        _apply(cfg, plugin, ctx, result, files)

    _write_reports(result, out_dir, rec)
    return result


def source_root_for_agent() -> Path:
    return default_repo_root()


def _apply(
    cfg: RunConfig, plugin: BackendPlugin, ctx: Context, result: RunResult, files: List[RepoFile]
) -> None:
    rec = result.recommendation
    if not rec.supported:
        result.apply_skipped = "this backend/stage combination is not supported; nothing to add"
        return
    if result.blocking_failures:
        result.apply_skipped = "blocking validation failures: " + ", ".join(
            c.name for c in result.blocking_failures
        )
        return
    if result.test_report and result.test_report.get("status") == "failed":
        result.apply_skipped = "generated unit tests failed before applying"
        return
    if result.needs_review and cfg.mapping is None:
        result.apply_skipped = (
            f"schema confidence {result.mapping.confidence:.2f} < {cfg.min_confidence:.2f}: review the mapping and "
            "re-run with --mapping <file> (or --llm on) to apply"
        )
        return

    source_root = Path(cfg.repo_root) if cfg.repo_root else default_repo_root()
    session = cfg.session or gitops.start_session(
        source_root, f"{ctx.slug}-{plugin.name}-{ctx.stage.value}", mode=cfg.git_mode, branch=cfg.branch
    )
    result.session = session
    try:
        tests_rel = {
            "megatron": "tests/unit_tests/backends/megatron",
            "torchtitan": "tests/unit_tests/backends/torchtitan",
            "megatron_bridge": "tests/unit_tests/backends/megatron_bridge",
        }[plugin.name]
        # Re-plan against the branch tree so schema/formatter edits made there are what gets verified.
        ctx.repo_root = session.work_root
        gitops.write_files(session, files, keep_edited=cfg.keep_branch_edits)
        gitops.write_files(
            session, build_test_files(ctx, plugin.name, tests_rel)
        )  # tests are always the pipeline's
        if session.kept:
            rec.notes.append(
                "Kept edits already on the branch (not regenerated): " + ", ".join(sorted(session.kept))
            )
        # everything changed on the branch (generated files + edits made by the LLM layer)
        changed = sorted(gitops.changed_paths(session))
        written = [p for p in changed if gitops.is_committable(p)]
        if len(written) != len(changed):
            rec.warnings.append(
                "Not committed (outside the agent's allowed paths): "
                + ", ".join(p for p in changed if p not in written)
            )
        core = [p for p in written if gitops.is_core_edit(p)]
        if core:
            # Enforced gate: edits to existing Primus code must not change any layout it already supports.
            compat = check_sft_backward_compat(session)
            if compat is not None:
                result.checks.append(compat)
                if not compat.passed:
                    result.apply_skipped = f"{compat.name}: {compat.detail}"
                    return
            existing = run_existing_sft_tests(session)
            if existing is not None:
                result.checks.append(existing)
                if not existing.passed:
                    result.apply_skipped = f"{existing.name}: {existing.detail}"
                    return
            note = (
                "Existing Primus code was modified on the branch: "
                + ", ".join(core)
                + ". Backward compatibility "
                "was verified on a fixed corpus of existing layouts"
            )
            note += (
                " and Primus' own SFT unit tests passed."
                if existing is not None
                else "; Primus' own SFT unit tests could NOT be run here (no torch): run "
                "tests/unit_tests/backends/megatron/test_sft_*.py in the Primus Docker image before merging."
            )
            result.recommendation.warnings.append(note)

        test_path = session.work_root / tests_rel / f"{test_basename(ctx)}.py"
        report = run_pytest(test_path, session.work_root, source_root_for_agent())
        result.test_report = {**report, "on_branch": True}
        if report["status"] != "passed":
            result.apply_skipped = f"tests did not pass on branch {session.branch} ({report['status']}); files left uncommitted for inspection"
            return
        if cfg.commit:
            msg = (
                f"Add {ctx.dataset} ({ctx.canonical.value}) for {plugin.name} {ctx.stage.value}\n\n"
                f"Generated by primus.agents.dataset_agent.\n"
                f"Schema: {', '.join(f'{k}<-{v}' for k, v in ctx.mapping.fields.items())} "
                f"(confidence {ctx.mapping.confidence:.2f}, {ctx.mapping.source}).\n"
                f"Checks: {summarize(result.checks)}"
            )
            gitops.commit(session, written, msg)
    except gitops.GitError as exc:
        result.apply_skipped = f"git: {exc}"


def _write_reports(result: RunResult, out_dir: Path, rec: Recommendation) -> None:
    (out_dir / "recommendation.md").write_text(render_markdown(result), encoding="utf-8")
    if rec.overlay:
        (out_dir / "overlay.yaml").write_text(yaml.safe_dump(rec.overlay, sort_keys=False), encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8"
    )


class NoSchemaError(RuntimeError):
    """No canonical mapping could be inferred; the LLM layer or ``--mapping`` must decide."""

    def __init__(self, profile: DatasetProfile, candidates: List[SchemaMapping], stage: Stage):
        self.profile, self.candidates, self.stage = profile, candidates, stage
        cols = ", ".join(f"{k}:{v}" for k, v in profile.columns.items())
        only_text = bool(candidates) and all(c.canonical is CanonicalType.TEXT for c in candidates)
        if stage.is_posttrain and only_text:
            msg = (
                f"'{profile.dataset}' only has raw text ({cols}); {stage.value} needs prompt/response pairs or chat "
                "turns. Use --stage pretrain, or choose an instruction/chat dataset."
            )
        else:
            msg = (
                f"Could not infer a {stage.value}-compatible schema for '{profile.dataset}'. Columns: {cols}. "
                "Provide --mapping <json> or run with --llm on."
            )
        super().__init__(msg)
