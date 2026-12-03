###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Branch-safety tests for the dataset agent: every Primus change must land on a NEW local branch."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from primus.agents.dataset_agent import gitops  # noqa: E402
from primus.agents.dataset_agent.backends.base import RepoFile  # noqa: E402
from primus.agents.dataset_agent.canonical import Stage  # noqa: E402
from primus.agents.dataset_agent.pipeline import RunConfig, run  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


def git(cwd, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "primus"
    (root / "primus" / "backends" / "megatron" / "sft").mkdir(parents=True)
    (root / "primus" / "backends" / "megatron" / "sft" / "schema.py").write_text("X = 1\n")
    (root / "README.md").write_text("hi\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


def test_worktree_session_leaves_the_users_checkout_untouched(repo):
    session = gitops.start_session(repo, "ds-a", mode="worktree")
    assert session.branch == "dataset-agent/ds-a" and session.work_root != repo
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert git(session.work_root, "rev-parse", "--abbrev-ref", "HEAD") == session.branch
    gitops.write_files(session, [RepoFile("examples/x/configs/dataset_agent/a.yaml", "a: 1\n")])
    assert git(repo, "status", "--porcelain") == ""  # nothing leaked into the main checkout
    sha = gitops.commit(session, ["examples/x/configs/dataset_agent/a.yaml"], "add a")
    assert sha and git(repo, "rev-parse", "main") != sha  # main did not move
    assert git(repo, "log", "-1", "--format=%s", session.branch) == "add a"


def test_existing_branches_are_never_reused_or_clobbered(repo):
    first = gitops.start_session(repo, "ds-a", worktree_dir=repo.parent / "w1")
    second = gitops.start_session(repo, "ds-a", worktree_dir=repo.parent / "w2")
    assert first.branch == "dataset-agent/ds-a" and second.branch == "dataset-agent/ds-a-2"
    with pytest.raises(gitops.GitError):
        gitops.start_session(repo, "x", branch="dataset-agent/ds-a", worktree_dir=repo.parent / "w3")


@pytest.mark.parametrize("name", ["main", "master"])
def test_protected_branch_names_are_refused(repo, name):
    with pytest.raises(gitops.GitError):
        gitops.start_session(repo, "x", branch=name, worktree_dir=repo.parent / "w")


def test_in_place_needs_a_clean_tracked_tree_and_restores_the_base_branch(repo):
    (repo / "README.md").write_text("dirty\n")
    with pytest.raises(gitops.GitError):
        gitops.start_session(repo, "ds-b", mode="in-place")
    git(repo, "checkout", "--", "README.md")
    session = gitops.start_session(repo, "ds-b", mode="in-place")
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == session.branch
    gitops.write_files(session, [RepoFile("tests/unit_tests/backends/megatron/t.py", "x = 1\n")])
    gitops.commit(session, ["tests/unit_tests/backends/megatron/t.py"], "t")
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"  # back where the user was


def test_writes_outside_the_tree_and_commit_on_wrong_branch_are_refused(repo):
    session = gitops.start_session(repo, "ds-c", worktree_dir=repo.parent / "w")
    with pytest.raises(gitops.GitError):
        gitops.write_files(session, [RepoFile("../escape.txt", "no")])
    with pytest.raises(gitops.GitError):
        gitops.write_files(session, [RepoFile("/etc/passwd-ish", "no")])
    git(session.work_root, "checkout", "-q", "-b", "somewhere-else")
    with pytest.raises(gitops.GitError):  # HEAD moved off the session branch -> refuse to write/commit
        gitops.write_files(session, [RepoFile("a.txt", "x")])


def test_only_listed_files_are_committed_and_nothing_is_pushed(repo):
    session = gitops.start_session(repo, "ds-d", worktree_dir=repo.parent / "w")
    gitops.write_files(session, [RepoFile("a.txt", "a"), RepoFile("b.txt", "b")])
    gitops.commit(session, ["a.txt"], "only a")
    assert git(session.work_root, "show", "--name-only", "--format=", "HEAD") == "a.txt"
    assert "b.txt" in git(session.work_root, "status", "--porcelain")
    # The module never invokes `git push` (the temp repo has no remote, so a push could not succeed anyway).
    assert '"push"' not in Path(gitops.__file__).read_text(encoding="utf-8")
    assert git(session.work_root, "remote") == ""


def test_editable_allowlist():
    assert gitops.is_editable("primus/backends/megatron/sft/schema.py")
    assert gitops.is_editable("primus/backends/megatron_bridge/recipes/ds_x/__init__.py")
    # the unit tests are the commit gate: the LLM must not be able to edit them
    assert not gitops.is_editable("tests/unit_tests/backends/megatron/test_ds_x_sft.py")
    assert gitops.is_committable("tests/unit_tests/backends/megatron/test_ds_x_sft.py")
    assert not gitops.is_committable("primus/core/anything.py")
    for denied in (
        "primus/backends/megatron/sft/dataset.py",
        "primus/core/anything.py",
        ".git/config",
        "primus/backends/megatron/../megatron/trainer.py",
        "third_party/Megatron-LM/x.py",
    ):
        assert not gitops.is_editable(denied), denied


def test_apply_end_to_end_commits_generated_files_on_a_new_branch(repo, tmp_path):
    rows = [{"text": f"document {i} " * 5} for i in range(40)]
    src = tmp_path / "data.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    result = run(
        RunConfig(
            dataset=str(src),
            backend="torchtitan",
            stage=Stage.PRETRAIN,
            out_dir=tmp_path / "out",
            repo_root=repo,
            apply=True,
            n_rows=40,
        )
    )
    assert result.session is not None, result.apply_skipped
    s = result.session
    assert s.branch.startswith("dataset-agent/") and s.commit_sha, result.apply_skipped
    assert result.test_report["on_branch"] and result.test_report["status"] == "passed"
    changed = git(repo, "show", "--name-only", "--format=", s.branch).splitlines()
    assert any(p.startswith("primus/backends/torchtitan/dataset_ext/ds_") for p in changed)
    assert any(p.startswith("tests/unit_tests/backends/torchtitan/test_ds_") for p in changed)
    assert (
        git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main" and git(repo, "status", "--porcelain") == ""
    )


def test_apply_is_skipped_without_touching_git_when_checks_block(repo, tmp_path):
    src = tmp_path / "bad.jsonl"
    src.write_text("".join(json.dumps({"text": ""}) + "\n" for _ in range(30)), encoding="utf-8")
    from primus.agents.dataset_agent.canonical import SchemaMapping

    mapping = SchemaMapping(dataset=str(src), canonical="text", fields={"text": "text"}, source="user")
    result = run(
        RunConfig(
            dataset=str(src),
            backend="torchtitan",
            stage=Stage.PRETRAIN,
            out_dir=tmp_path / "o",
            repo_root=repo,
            apply=True,
            mapping=mapping,
        )
    )
    assert result.session is None and result.apply_skipped
    assert git(repo, "branch", "--list").split() == ["*", "main"]


# ---------------------------------------------------------------- LLM file guard (enforced)


def test_llm_file_guard_confines_edits_to_the_branch_allowlist(repo, tmp_path):
    pytest.importorskip("claude_agent_sdk")
    from primus.agents.dataset_agent import agent

    cfg = RunConfig(
        dataset="x", backend="megatron", stage=Stage.SFT, repo_root=repo, apply=True, out_dir=tmp_path / "o"
    )
    state = agent._State(cfg, None)
    hook = agent._guard(state)

    def decide(tool, path):
        out = asyncio.run(hook({"tool_name": tool, "tool_input": {"file_path": str(path)}}, None, None))
        return out.get("hookSpecificOutput", {}).get("permissionDecision", "allow")

    schema_main = repo / "primus/backends/megatron/sft/schema.py"
    assert decide("Edit", schema_main) == "deny"  # no branch yet: nothing is writable
    assert decide("Read", schema_main) == "allow"
    assert decide("Read", "/etc/passwd") == "deny"

    state.session = gitops.start_session(repo, "g", worktree_dir=repo.parent / "wg")
    wt = state.session.work_root
    assert decide("Edit", schema_main) == "deny"  # still the user's checkout, not the branch
    assert decide("Edit", wt / "primus/backends/megatron/sft/schema.py") == "allow"
    assert decide("Write", wt / "primus/backends/megatron/sft/dataset.py") == "deny"  # not on the allow-list
    assert decide("Write", wt / ".git" / "config") == "deny"
    assert decide("Write", wt / "tests/unit_tests/backends/megatron/test_ds_x_sft.py") == "deny"  # locked
    assert decide("Write", wt / "primus/backends/torchtitan/dataset_ext/ds_x.py") == "allow"


# ---------------------------------------------------------------- LLM-authored changes: gates and preservation

REAL_SFT = Path(__file__).resolve().parents[3] / "primus" / "backends" / "megatron" / "sft"
SCHEMA_REL = "primus/backends/megatron/sft/schema.py"


@pytest.fixture()
def sft_repo(tmp_path):
    """A temp git repo holding Primus' real Megatron SFT schema/formatters."""
    root = tmp_path / "primus"
    dest = root / "primus" / "backends" / "megatron" / "sft"
    dest.mkdir(parents=True)
    for name in ("schema.py", "formatters.py"):
        shutil.copy(REAL_SFT / name, dest / name)
    git(root, "init", "-q", "-b", "main")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


def _additive_edit(text: str) -> str:
    """What a good LLM edit looks like: new aliases appended after the existing ones."""
    text = text.replace(
        'instruction = sample.get("question", "")',
        'instruction = sample.get("question")\n        if instruction is None:\n'
        '            instruction = sample.get("user_query", "")',
    )
    text = text.replace(
        "        # SQuAD has `context` instead of `input`",
        '        if response is None:\n            response = sample.get("assistant_reply")\n\n'
        "        # SQuAD has `context` instead of `input`",
    )
    return text.replace(
        'system_prompt=_coerce_optional_text(sample.get("system")),',
        'system_prompt=_coerce_optional_text(sample.get("system", sample.get("sys_msg"))),',
    )


def test_backward_compat_gate_accepts_additive_and_rejects_behaviour_changes(sft_repo):
    from primus.agents.dataset_agent.regression import check_sft_backward_compat

    session = gitops.start_session(sft_repo, "bc", worktree_dir=sft_repo.parent / "wbc")
    schema = session.work_root / SCHEMA_REL
    original = schema.read_text(encoding="utf-8")
    assert check_sft_backward_compat(session) is None  # nothing edited -> gate not applicable

    schema.write_text(_additive_edit(original), encoding="utf-8")
    ok = check_sft_backward_compat(session)
    assert ok.passed, ok.detail

    # break an existing precedence rule: 'prompt' now wins over 'instruction'
    broken = original.replace(
        'instruction = sample.get("instruction")\n        if instruction is None:\n            instruction = sample.get("prompt")',
        'instruction = sample.get("prompt")\n        if instruction is None:\n            instruction = sample.get("instruction")',
    )
    assert broken != original
    schema.write_text(broken, encoding="utf-8")
    bad = check_sft_backward_compat(session)
    assert not bad.passed and bad.blocking and "additive" in bad.detail

    schema.write_text("def oops(:\n", encoding="utf-8")  # does not even import
    assert not check_sft_backward_compat(session).passed


def test_write_files_keeps_edits_but_regenerates_untouched_files(repo):
    session = gitops.start_session(repo, "keep", worktree_dir=repo.parent / "wk")
    a = "examples/x/configs/dataset_agent/a.yaml"
    gitops.write_files(session, [RepoFile(a, "v: 1\n")])
    gitops.write_files(session, [RepoFile(a, "v: 2\n")], keep_edited=True)  # untouched -> regenerated
    assert (session.work_root / a).read_text() == "v: 2\n"
    (session.work_root / a).write_text("v: edited-by-llm\n")
    gitops.write_files(session, [RepoFile(a, "v: 3\n")], keep_edited=True)  # edited -> preserved
    assert (session.work_root / a).read_text() == "v: edited-by-llm\n" and session.kept == [a]
    gitops.write_files(session, [RepoFile(a, "v: 4\n")])  # without keep_edited it is overwritten again
    assert (session.work_root / a).read_text() == "v: 4\n" and session.kept == []


def _custom_columns_jsonl(tmp_path):
    rows = [
        {"sys_msg": "Be brief.", "user_query": f"question {i}?", "assistant_reply": f"answer {i}."}
        for i in range(40)
    ]
    src = tmp_path / "custom.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return src


def _custom_mapping(src):
    from primus.agents.dataset_agent.canonical import SchemaMapping

    return SchemaMapping(
        dataset=str(src),
        canonical="instruction",
        fields={"instruction": "user_query", "output": "assistant_reply", "system": "sys_msg"},
        source="llm",
    )


def test_native_gap_is_fixed_by_a_branch_edit_to_primus_and_then_committed(sft_repo, tmp_path):
    """The flow the LLM performs: scaffold -> see native gap -> edit schema.py on the branch -> commit."""
    src, out = _custom_columns_jsonl(tmp_path), tmp_path / "out"
    session = gitops.start_session(sft_repo, "native", worktree_dir=sft_repo.parent / "wn")
    cfg = RunConfig(
        dataset=str(src),
        backend="megatron",
        stage=Stage.SFT,
        out_dir=out,
        repo_root=session.work_root,
        mapping=_custom_mapping(src),
        apply=True,
        commit=False,
        keep_branch_edits=True,
        session=session,
        options={"upstream_root": str(sft_repo)},
    )
    first = run(cfg)
    gap = [c for c in first.checks if c.name == "native_schema_compat"]
    assert gap and not gap[0].passed  # Primus cannot parse these columns yet

    schema = session.work_root / SCHEMA_REL
    schema.write_text(_additive_edit(schema.read_text(encoding="utf-8")), encoding="utf-8")  # the LLM's edit

    import dataclasses

    final = run(dataclasses.replace(cfg, commit=True))
    assert final.session.commit_sha, final.apply_skipped
    assert any(c.name == "sft_backward_compat" and c.passed for c in final.checks)
    assert next(c for c in final.checks if c.name == "native_schema_compat").passed
    committed = git(sft_repo, "show", "--name-only", "--format=", session.branch).splitlines()
    assert SCHEMA_REL in committed
    assert any(p.startswith("tests/unit_tests/backends/megatron/test_ds_") for p in committed)
    assert (
        git(sft_repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
        and git(sft_repo, "status", "--porcelain") == ""
    )
    assert any("Existing Primus code was modified" in w for w in final.recommendation.warnings)


def test_a_behaviour_changing_edit_is_never_committed(sft_repo, tmp_path):
    src = _custom_columns_jsonl(tmp_path)
    session = gitops.start_session(sft_repo, "breaking", worktree_dir=sft_repo.parent / "wb")
    schema = session.work_root / SCHEMA_REL
    text = _additive_edit(schema.read_text(encoding="utf-8")).replace(
        'instruction = sample.get("instruction")\n        if instruction is None:\n            instruction = sample.get("prompt")',
        'instruction = sample.get("prompt")\n        if instruction is None:\n            instruction = sample.get("instruction")',
    )
    schema.write_text(text, encoding="utf-8")
    result = run(
        RunConfig(
            dataset=str(src),
            backend="megatron",
            stage=Stage.SFT,
            out_dir=tmp_path / "o",
            repo_root=session.work_root,
            mapping=_custom_mapping(src),
            apply=True,
            keep_branch_edits=True,
            session=session,
            options={"upstream_root": str(sft_repo)},
        )
    )
    assert result.apply_skipped and "sft_backward_compat" in result.apply_skipped
    assert result.session.commit_sha is None
    assert git(sft_repo, "log", "--oneline", session.branch).count("\n") == 0  # still only the base commit


def test_cli_defaults_to_llm_and_to_creating_a_branch():
    from primus.agents.dataset_agent import cli

    ns = cli._parse_args(["--dataset", "x", "--backend", "megatron", "--stage", "sft"])
    assert ns.llm == "on" and ns.apply is True
    assert (
        cli._parse_args(["--dataset", "x", "--backend", "megatron", "--stage", "sft", "--dry-run"]).apply
        is False
    )


# ----------------------------------------------------------------------------------------------
# A conversation format that does not exist in Primus is created on the branch (by the LLM layer)
# ----------------------------------------------------------------------------------------------
FORMATTERS_REL = "primus/backends/megatron/sft/formatters.py"

NEW_FORMATTER = '''\
class MistralInstFormatter(ConversationFormatter):
    """Mistral ``[INST] ... [/INST]`` format with response-only supervision."""

    def format_sample(self, sample: SFTSample) -> FormattedSFTSample:
        sample = collapse_messages_to_single_turn(sample)
        user = sample.instruction
        if sample.input_text:
            user = f"{sample.instruction}\\n\\n{sample.input_text}"
        return FormattedSFTSample(
            segments=(
                TextSegment(text=f"<s>[INST] {user} [/INST]"),
                TextSegment(text=f" {sample.response}</s>", supervise=True),
            )
        )


'''
REGISTER = '    if name == "mistral_inst":\n        return MistralInstFormatter()\n'


def _add_format(text: str, cls: str = NEW_FORMATTER) -> str:
    text = text.replace("def create_formatter(name: str)", cls + "def create_formatter(name: str)", 1)
    head, sep, tail = text.partition("def create_formatter(name: str)")
    i = tail.index("    raise ValueError(")  # register right before the final raise, whatever its wrapping
    return head + sep + tail[:i] + REGISTER + tail[i:]


def _qa_jsonl(tmp_path):
    rows = [
        {"instruction": f"Please explain test concept number {i} in one sentence.", "output": f"Concept {i}."}
        for i in range(40)
    ]
    src = tmp_path / "qa.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return src


def _format_cfg(src, session, sft_repo, tmp_path, fmt="mistral_inst"):
    from primus.agents.dataset_agent.canonical import SchemaMapping

    return RunConfig(
        dataset=str(src),
        backend="megatron",
        stage=Stage.SFT,
        out_dir=tmp_path / "out",
        repo_root=session.work_root,
        mapping=SchemaMapping(
            dataset=str(src),
            canonical="instruction",
            fields={"instruction": "instruction", "output": "output"},
            conversation_format=fmt,
            source="llm",
        ),
        apply=True,
        commit=False,
        keep_branch_edits=True,
        session=session,
        options={"upstream_root": str(sft_repo)},
    )


def test_supported_formats_are_discovered_from_the_branch_source(sft_repo):
    from primus.agents.dataset_agent.primus_sft import load_sft_api

    assert set(load_sft_api(sft_repo)["supported_formats"]) >= {"alpaca", "chatml", "messages", "squad"}
    f = sft_repo / FORMATTERS_REL
    f.write_text(_add_format(f.read_text(encoding="utf-8")), encoding="utf-8")
    assert "mistral_inst" in load_sft_api(sft_repo)["supported_formats"]


def test_format_name_is_validated_and_survives_the_mapping_round_trip():
    from primus.agents.dataset_agent.canonical import SchemaMapping

    m = SchemaMapping(
        dataset="d", canonical="instruction", fields={"instruction": "a", "output": "b"},
        conversation_format="mistral_inst",
    )  # fmt: skip
    assert SchemaMapping.from_json(json.dumps(m.to_dict())).conversation_format == "mistral_inst"
    with pytest.raises(ValueError):
        SchemaMapping(
            dataset="d", canonical="instruction", fields={"instruction": "a", "output": "b"},
            conversation_format="Evil; rm -rf /",
        )  # fmt: skip


def test_missing_format_blocks_and_tells_the_llm_exactly_what_to_add(sft_repo, tmp_path):
    src = _qa_jsonl(tmp_path)
    session = gitops.start_session(sft_repo, "fmt-missing", worktree_dir=sft_repo.parent / "wfm")
    result = run(_format_cfg(src, session, sft_repo, tmp_path))
    missing = next(c for c in result.checks if c.name == "conversation_format_defined")
    assert not missing.passed and missing.blocking
    assert "create_formatter" in missing.detail and "formatters.py" in missing.detail
    assert result.apply_skipped and "conversation_format_defined" in result.apply_skipped
    assert result.session is None or result.session.commit_sha is None


def test_new_format_is_created_on_the_branch_verified_and_committed(sft_repo, tmp_path):
    import dataclasses

    src = _qa_jsonl(tmp_path)
    session = gitops.start_session(sft_repo, "fmt-new", worktree_dir=sft_repo.parent / "wfn")
    cfg = _format_cfg(src, session, sft_repo, tmp_path)
    assert run(cfg).apply_skipped  # 1. format missing

    f = session.work_root / FORMATTERS_REL  # 2. the LLM's edit
    f.write_text(_add_format(f.read_text(encoding="utf-8")), encoding="utf-8")

    final = run(dataclasses.replace(cfg, commit=True))  # 3. verified + committed
    assert final.session.commit_sha, final.apply_skipped
    names = {c.name: c for c in final.checks}
    assert names["conversation_format_defined"].passed
    assert names["loss_mask_correct"].passed
    assert names["sft_backward_compat"].passed  # existing formats untouched
    assert (
        final.recommendation.overlay["modules"]["post_trainer"]["overrides"]["sft_conversation_format"]
        == "mistral_inst"
    )
    assert any("is NEW" in n for n in final.recommendation.notes)
    committed = git(sft_repo, "show", "--name-only", "--format=", session.branch).splitlines()
    assert FORMATTERS_REL in committed
    assert any("dataset_agent/" in p and p.endswith(".yaml") for p in committed)
    assert git(sft_repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert git(sft_repo, "status", "--porcelain") == ""  # the user's checkout stays untouched


def test_a_new_format_that_trains_on_the_prompt_is_never_committed(sft_repo, tmp_path):
    bad = NEW_FORMATTER.replace(
        'TextSegment(text=f"<s>[INST] {user} [/INST]")',
        'TextSegment(text=f"<s>[INST] {user} [/INST]", supervise=True)',
    )
    assert bad != NEW_FORMATTER
    src = _qa_jsonl(tmp_path)
    session = gitops.start_session(sft_repo, "fmt-bad", worktree_dir=sft_repo.parent / "wfb")
    f = session.work_root / FORMATTERS_REL
    f.write_text(_add_format(f.read_text(encoding="utf-8"), bad), encoding="utf-8")
    result = run(_format_cfg(src, session, sft_repo, tmp_path))
    mask = next(c for c in result.checks if c.name == "loss_mask_correct")
    assert not mask.passed and "supervised" in mask.detail
    assert result.apply_skipped and "loss_mask_correct" in result.apply_skipped
    assert result.session is None or result.session.commit_sha is None


def test_adding_a_format_cannot_smuggle_in_a_change_to_an_existing_one(sft_repo, tmp_path):
    src = _qa_jsonl(tmp_path)
    session = gitops.start_session(sft_repo, "fmt-smuggle", worktree_dir=sft_repo.parent / "wfs")
    f = session.work_root / FORMATTERS_REL
    text = _add_format(f.read_text(encoding="utf-8"))
    text = text.replace("### Response:\\n", "### Answer:\\n", 1)  # silently changes alpaca
    assert text != _add_format(f.read_text(encoding="utf-8"))
    f.write_text(text, encoding="utf-8")
    result = run(_format_cfg(src, session, sft_repo, tmp_path))
    assert result.apply_skipped and "sft_backward_compat" in result.apply_skipped
    assert result.session.commit_sha is None


def test_existing_formats_pass_the_loss_mask_check_on_their_native_data(sft_repo, tmp_path):
    """alpaca / chatml / messages / squad must all satisfy loss_mask_correct (no false positives)."""
    from primus.agents.dataset_agent.backends.megatron import _mask_problem
    from primus.agents.dataset_agent.primus_sft import load_sft_api

    api = load_sft_api(sft_repo)
    chat = {"messages": [{"role": "user", "content": "A long enough user question?"}, {"role": "assistant", "content": "Reply one."}, {"role": "user", "content": "Another long enough question?"}, {"role": "assistant", "content": "Reply two."}]}  # fmt: skip
    qa = {"instruction": "Please explain concept 7 in one sentence.", "input": "Some context here.", "output": "Concept 7."}  # fmt: skip
    for fmt in ("alpaca", "chatml", "messages", "squad"):
        assert _mask_problem(api, api["create_formatter"](fmt), qa) is None, fmt
    for fmt in ("messages", "chatml", "squad"):
        assert _mask_problem(api, api["create_formatter"](fmt), chat) is None, fmt


def test_cli_accepts_conversation_format():
    from primus.agents.dataset_agent import cli

    ns = cli._parse_args(
        ["--dataset", "x", "--backend", "megatron", "--stage", "sft", "--conversation-format", "mistral_inst"]
    )
    assert cli._config_from_args(ns).conversation_format == "mistral_inst"
