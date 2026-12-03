###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Branch discipline for every change the agent makes to Primus.

Rules (enforced here, not left to the caller or the LLM):

* Changes are only ever written on a NEW local branch, created from the current
  HEAD. Existing branches are never reused or modified.
* The default mode is a ``git worktree``, so the user's checkout, current
  branch and uncommitted work are not touched at all. ``in-place`` mode checks
  the branch out in the main checkout and requires a clean tracked tree.
* Only files the agent wrote are staged; commits never use ``--no-verify``.
* Nothing is ever pushed.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROTECTED = {"main", "master", "develop", "release"}

# What the LLM layer may create/edit on the agent branch. Anything else is refused by the tool guard.
# The two Megatron SFT files are the only *existing* Primus code it may modify (to teach
# SFTSample.from_mapping a new column layout; gated by regression.py); everything else is new,
# dataset-specific files. The unit tests are deliberately NOT editable by the LLM: they are the
# gate that decides whether anything gets committed, so only the pipeline writes them.
CORE_EDITABLE = (
    "primus/backends/megatron/sft/schema.py",
    "primus/backends/megatron/sft/formatters.py",
)
GENERATED_PREFIXES = (
    "primus/backends/torchtitan/dataset_ext/",
    "primus/backends/megatron_bridge/recipes/ds_",
    "examples/megatron/configs/dataset_agent/",
    "examples/torchtitan/configs/dataset_agent/",
    "examples/megatron_bridge/configs/dataset_agent/",
)


def is_editable(rel_path: str) -> bool:
    rel = os.path.normpath(rel_path).replace(os.sep, "/")
    return rel in CORE_EDITABLE or any(rel.startswith(p) for p in GENERATED_PREFIXES)


TEST_PREFIX = "tests/unit_tests/backends/"


def is_committable(rel_path: str) -> bool:
    """Paths the pipeline may commit: the LLM-editable set plus the pipeline-written tests/fixtures."""
    rel = os.path.normpath(rel_path).replace(os.sep, "/")
    return is_editable(rel) or rel.startswith(TEST_PREFIX)


def is_core_edit(rel_path: str) -> bool:
    return os.path.normpath(rel_path).replace(os.sep, "/") in CORE_EDITABLE


BRANCH_PREFIX = "dataset-agent/"


class GitError(RuntimeError):
    pass


def _run(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, env=env)
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()}")
    return proc


def repo_toplevel(path: Path) -> Path:
    out = _run(Path(path), "rev-parse", "--show-toplevel").stdout.strip()
    return Path(out)


def current_branch(path: Path) -> str:
    return _run(Path(path), "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def has_tracked_changes(path: Path) -> bool:
    return bool(_run(Path(path), "status", "--porcelain", "--untracked-files=no").stdout.strip())


def _branch_exists(repo: Path, name: str) -> bool:
    return _run(repo, "show-ref", "--verify", "--quiet", f"refs/heads/{name}", check=False).returncode == 0


def sanitize_branch(name: str) -> str:
    name = re.sub(r"[^0-9A-Za-z._/-]+", "-", name).strip("-/.")
    return re.sub(r"/{2,}", "/", name) or "dataset"


@dataclass
class BranchSession:
    repo_root: Path  # the user's checkout
    work_root: Path  # where the agent writes files (== repo_root for in-place)
    branch: str
    base_branch: str  # branch (or "HEAD") the new branch was cut from
    base_sha: str
    mode: str  # "worktree" | "in-place"
    commit_sha: Optional[str] = None
    generated: Dict[str, str] = field(default_factory=dict)  # path -> sha256 of what the pipeline last wrote
    kept: List[str] = field(default_factory=list)  # files left alone because someone else edited them

    def describe(self) -> str:
        lines = [
            f"branch:    {self.branch}  (local only, never pushed; cut from {self.base_branch} @ {self.base_sha[:9]})",
            (
                f"worktree:  {self.work_root}"
                if self.mode == "worktree"
                else f"checkout:  {self.work_root} (in-place)"
            ),
        ]
        if self.commit_sha:
            lines.append(f"commit:    {self.commit_sha[:9]}")
        lines += [
            "review:    " + f"git -C {self.repo_root} diff --stat {self.base_sha[:9]}..{self.branch}",
            "adopt:     " + f"git -C {self.repo_root} merge {self.branch}   # or open a PR from it yourself",
            "discard:   "
            + (
                f"git -C {self.repo_root} worktree remove {self.work_root} && git -C {self.repo_root} branch -D {self.branch}"
                if self.mode == "worktree"
                else f"git -C {self.repo_root} branch -D {self.branch}"
            ),
        ]
        return "\n".join(lines)


def start_session(
    repo_hint: Path,
    name_hint: str,
    mode: str = "worktree",
    branch: Optional[str] = None,
    worktree_dir: Optional[Path] = None,
) -> BranchSession:
    """Create a fresh local branch for the agent's changes."""
    if mode not in ("worktree", "in-place"):
        raise GitError(f"mode must be 'worktree' or 'in-place', got {mode!r}")
    repo = repo_toplevel(repo_hint)
    base_branch = current_branch(repo)
    base_sha = _run(repo, "rev-parse", "HEAD").stdout.strip()

    if branch:
        name = sanitize_branch(branch)
        if _branch_exists(repo, name):
            raise GitError(
                f"branch '{name}' already exists; the agent only creates new branches. Pick another --branch."
            )
    else:
        stem = BRANCH_PREFIX + sanitize_branch(name_hint)
        name, i = stem, 1
        while _branch_exists(repo, name):
            i += 1
            name = f"{stem}-{i}"
    if name in PROTECTED or name == base_branch:
        raise GitError(f"refusing to use protected/current branch name '{name}'")

    if mode == "in-place":
        if has_tracked_changes(repo):
            raise GitError(
                "in-place mode needs a clean tracked tree (commit/stash first) or use the default worktree mode"
            )
        _run(repo, "checkout", "-b", name)
        return BranchSession(repo, repo, name, base_branch, base_sha, "in-place")

    path = Path(worktree_dir) if worktree_dir else repo.parent / f"{repo.name}-{name.replace('/', '-')}"
    if path.exists():
        raise GitError(f"worktree path {path} already exists")
    _run(repo, "worktree", "add", "-b", name, str(path), base_sha)
    return BranchSession(repo, path, name, base_branch, base_sha, "worktree")


def _safe_target(session: BranchSession, rel: str) -> Path:
    target = (session.work_root / rel).resolve()
    root = session.work_root.resolve()
    if root != target and root not in target.parents:
        raise GitError(f"refusing to write outside the working tree: {rel}")
    return target


def assert_on_session_branch(session: BranchSession) -> None:
    now = current_branch(session.work_root)
    if now != session.branch:
        raise GitError(f"expected to be on '{session.branch}' but HEAD is '{now}'; refusing to write/commit")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_files(
    session: BranchSession, files: Sequence["RepoFileLike"], keep_edited: bool = False
) -> List[str]:
    """Write ``files`` into the session's working tree; returns the relative paths written.

    With ``keep_edited`` a file that already exists and differs from what this session last wrote
    (i.e. the LLM or a human changed it) is left alone and recorded in ``session.kept``.
    """
    assert_on_session_branch(session)
    written: List[str] = []
    for f in files:
        target = _safe_target(session, f.path)
        if f.only_if_missing and target.exists():
            continue
        if keep_edited and target.exists():
            if _sha(target.read_text(encoding="utf-8")) != session.generated.get(f.path):
                if f.path not in session.kept:
                    session.kept.append(f.path)
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f.content, encoding="utf-8")
        session.generated[f.path] = _sha(f.content)
        if f.path in session.kept:
            session.kept.remove(f.path)
        written.append(f.path)
    return written


def base_file(session: BranchSession, rel: str) -> Optional[str]:
    """Content of ``rel`` at the commit the branch was cut from (``None`` if it did not exist)."""
    proc = _run(session.repo_root, "show", f"{session.base_sha}:{rel}", check=False)
    return proc.stdout if proc.returncode == 0 else None


def changed_paths(session: BranchSession) -> List[str]:
    """Every path changed/added in the session tree (includes edits made by file tools)."""
    out = _run(session.work_root, "status", "--porcelain", "--untracked-files=all").stdout
    paths = []
    for line in out.splitlines():
        entry = line[3:]
        if " -> " in entry:
            entry = entry.split(" -> ")[-1]
        paths.append(entry.strip().strip('"'))
    return paths


def commit(
    session: BranchSession, rel_paths: Sequence[str], message: str, restore_base: bool = True
) -> Optional[str]:
    """Stage exactly ``rel_paths`` and commit on the session branch. Never pushes."""
    assert_on_session_branch(session)
    if not rel_paths:
        return None
    for rel in rel_paths:
        _safe_target(session, rel)
    _run(session.work_root, "add", "--", *rel_paths)
    if not _run(session.work_root, "diff", "--cached", "--name-only").stdout.strip():
        return None

    cfg = lambda key: _run(session.work_root, "config", key, check=False).stdout.strip()  # noqa: E731
    env_args: List[str] = []
    if not cfg("user.name"):
        env_args += ["-c", "user.name=dataset-agent"]
    if not cfg("user.email"):
        env_args += ["-c", "user.email=dataset-agent@localhost"]
    _run(session.work_root, *env_args, "commit", "-m", message)
    session.commit_sha = _run(session.work_root, "rev-parse", "HEAD").stdout.strip()

    if session.mode == "in-place" and restore_base and session.base_branch not in ("HEAD", ""):
        _run(session.repo_root, "checkout", session.base_branch)
    return session.commit_sha


class RepoFileLike:  # structural type for write_files (avoids importing backends here)
    path: str
    content: str
    only_if_missing: bool
