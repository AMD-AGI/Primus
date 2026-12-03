###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""LLM layer built on the Claude Agent SDK (``pip install claude-agent-sdk``).

The LLM is the *author* of the change to Primus; the deterministic code is its toolbox and its judge.

* The LLM decides the schema mapping (heuristics are only hints), opens the local branch, scaffolds the
  backend glue on it, and edits Primus where the dataset needs it (``SFTSample.from_mapping`` for
  Megatron SFT, the generated dataset modules/recipes for TorchTitan and Megatron-Bridge).
* Code decides what is allowed and what counts as done: the checks, the pipeline-written unit tests,
  and the backward-compatibility gate on edits to existing Primus code. A commit only happens through
  ``finalize`` and only when all of them pass.

Safety is enforced in code, not in the prompt: the model has no shell, a ``PreToolUse`` hook confines
file tools to an allow-list of paths inside the agent's own branch (the unit tests are not on it), and
the only way to create that branch is the ``open_branch`` tool (which goes through ``gitops`` and
never pushes).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    TextBlock,
    create_sdk_mcp_server,
    query,
    tool,
)

from primus.agents.dataset_agent import gitops
from primus.agents.dataset_agent.canonical import CanonicalType, SchemaMapping, Stage, slugify
from primus.agents.dataset_agent.infer import infer_candidates
from primus.agents.dataset_agent.llm_preflight import LLMUnavailable, apply_settings_env, check_gateway
from primus.agents.dataset_agent.pipeline import (
    RunConfig,
    RunResult,
    default_out_dir,
    run,
)
from primus.agents.dataset_agent.primus_sft import default_repo_root, existing_formats
from primus.agents.dataset_agent.profile import DatasetProfile, load_profile

SERVER = "primus_dataset"
MAX_TURNS = 40
DEFAULT_BUDGET_USD = float(os.environ.get("DATASET_AGENT_MAX_BUDGET_USD", "3.0"))

SYSTEM_PROMPT = """\
You are the Primus dataset onboarding engineer. Goal: add a Hugging Face dataset's schema to Primus so it
runs on a training backend (megatron, torchtitan, megatron_bridge) for pretrain, sft or lora, and prove
it with unit tests. YOU make the changes to Primus; tools give you facts, scaffolding and verification,
and code (not you) decides whether the result may be committed.

Canonical schemas (map the dataset to exactly one):
- text:        fields {text}
- instruction: fields {instruction, output, input?, system?}
- chat:        fields {messages}; chat_style "openai" (role/content) or "sharegpt" (from/value)
A field value is a dotted path into the raw row, e.g. "answers.text.0".

Workflow when branch changes are enabled (--apply):
1. inspect_dataset: read columns and sample rows. The heuristic candidates are hints; override wrong ones.
2. evaluate_mapping: decide the schema; read failing/warning checks and iterate (max ~4 tries).
3. open_branch: all changes happen on this new local branch/worktree.
4. scaffold_branch: writes the generated config/glue and the (locked) unit tests onto the branch and
   runs them there. Then YOU improve the change where the checks or the data call for it:
   - megatron + sft/lora, check `native_schema_compat` fails (Megatron cannot parse the raw columns):
     add the schema to Primus by editing primus/backends/megatron/sft/schema.py (SFTSample.from_mapping)
     so these columns are understood natively. Read the file first. Make a minimal ADDITIVE change:
     leave every existing branch/alias/precedence untouched and add the new fallbacks after them. A
     code-enforced gate replays existing layouts against the base commit and refuses any behaviour change.
   - megatron + sft/lora, CONVERSATION FORMAT. A format FITS the dataset when every sample parses with it,
     the loss mask supervises only the response, and multi-turn data is not cut down. The checks
     `conversation_format_defined` and `conversation_format_fits` report this.
       * The user's requested format (if any) is used when it exists AND fits. Do nothing else for it.
       * If it is missing, or it exists but does not fit, CREATE a formatter with a NEW lowercase name that is
         not in the "already in Primus" list, and set `conversation_format` to that name in the mapping.
       * With no request, the code already picks an existing format that fits. Create one only when the
         checks show that no existing format fits (e.g. the model needs a Llama-3 or Mistral [INST] template).
     To create a formatter, in this order:
       a. evaluate_mapping with the new name: it fails `conversation_format_defined`;
       b. open_branch, Read primus/backends/megatron/sft/formatters.py and schema.py;
       c. add a `ConversationFormatter` subclass in formatters.py (see AlpacaFormatter/ChatMLFormatter): build
          `TextSegment`s, set `supervise=True` ONLY on the assistant/response text, keep multi-turn data (use
          `supports_messages = True`, like OpenAIMessagesFormatter), and register the new name in
          `create_formatter`. Do not change any existing formatter or registration.
       d. scaffold_branch: `conversation_format_defined`, `conversation_format_fits` and `loss_mask_correct`
          must pass, and the backward-compat gate (existing formats stay byte-identical) must pass.
   - torchtitan / megatron_bridge: they have no named format registry; the prompt template is part of the
     generated dataset module. Read the generated files (primus/backends/torchtitan/dataset_ext/ds_*.py,
     primus/backends/megatron_bridge/recipes/ds_*/) and edit them if the dataset needs a different prompt
     template or something else the generator cannot express (that IS creating the format in that backend).
     Keep them importable and keep the processor contract.
   - Otherwise the generated files are the change; leave them alone.
5. scaffold_branch again after every edit (your edits to generated files are preserved, not regenerated)
   until unit tests and checks pass.
6. finalize: re-verifies and commits on the branch. Only then say it is done.

Workflow without --apply: inspect_dataset -> evaluate_mapping -> finalize (recommendations only).
Never call open_branch or edit files in that mode. If a new conversation format would be needed, say so and
tell the user to re-run with --apply; do not pretend it exists.

Hard rules:
- You have no shell. Branching and commits only happen through tools. Never try to run git.
- You may only write inside the branch worktree, to the paths the guard allows. The unit tests are locked:
  never try to edit or weaken them; fix the code or the mapping instead.
- Never invent CLI commands, flags or config keys. Only repeat commands that tools returned.
- Never claim a check passed unless a tool result says so. If you cannot fix a blocking failure, say so.
- Final answer: SHORT summary - schema chosen and why, what you changed in Primus (files), check/test
  results, branch and commit. For "how to run it" quote ONLY the `commands` returned by finalize.
  Do not paste file contents.
"""

MAPPING_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "canonical": {"type": "string", "enum": [c.value for c in CanonicalType]},
        "fields": {
            "type": "object",
            "description": "canonical field -> dotted path in the raw row",
            "additionalProperties": {"type": "string"},
        },
        "chat_style": {"type": "string", "enum": ["openai", "sharegpt"]},
        "conversation_format": {
            "type": "string",
            "description": "prompt format to render samples with (megatron sft/lora: an existing format that fits, "
            "or a NEW lowercase name you create on the branch). Omit to let the code pick an existing format that fits.",
        },
        "rationale": {"type": "string"},
    },
    "required": ["canonical", "fields"],
}


class _State:
    def __init__(self, cfg: RunConfig, prior: Optional[RunResult]):
        self.cfg = cfg
        self.original_root = Path(cfg.repo_root) if cfg.repo_root else default_repo_root()
        self.out_dir = Path(cfg.out_dir) if cfg.out_dir else default_out_dir(cfg)
        self.profile: Optional[DatasetProfile] = prior.profile if prior else None
        self.session: Optional[gitops.BranchSession] = None
        self.final: Optional[RunResult] = None
        self.last: Optional[RunResult] = prior

    def read_roots(self) -> List[Path]:
        roots = [self.original_root, self.out_dir]
        if self.session:
            roots.append(self.session.work_root)
        return [r.resolve() for r in roots]

    def write_roots(self) -> List[Path]:
        return [self.session.work_root.resolve()] if self.session else []

    def ensure_profile(self) -> DatasetProfile:
        if self.profile is None:
            self.profile = load_profile(self.cfg.dataset, self.cfg.config, self.cfg.split, self.cfg.n_rows)
        return self.profile

    def run_cfg(self, mapping: SchemaMapping, apply: bool) -> RunConfig:
        root = self.session.work_root if self.session else self.original_root
        options = {**self.cfg.options, "upstream_root": str(self.original_root)}
        return dataclasses.replace(
            self.cfg,
            mapping=mapping,
            apply=apply,
            repo_root=root,
            out_dir=self.out_dir,
            session=self.session,
            keep_branch_edits=True,
            options=options,
        )


def _text(payload: Any, is_error: bool = False) -> Dict[str, Any]:
    body = payload if isinstance(payload, str) else json.dumps(payload, indent=2, default=str)
    out: Dict[str, Any] = {"content": [{"type": "text", "text": body}]}
    if is_error:
        out["is_error"] = True
    return out


def _brief(result: RunResult) -> Dict[str, Any]:
    interesting = [c.to_dict() for c in result.checks if not (c.passed and c.severity != "warn")]
    return {
        "ok": result.ok,
        "supported": result.recommendation.supported,
        "summary": result.recommendation.summary,
        "schema": result.mapping.to_dict(),
        "failing_or_warning_checks": interesting,
        "checks_passed": sum(c.passed for c in result.checks),
        "checks_total": len(result.checks),
        "unit_tests": result.test_report
        and {k: result.test_report[k] for k in ("status", "output") if k in result.test_report},
        "warnings": result.recommendation.warnings,
        "commands": result.recommendation.commands,
        "notes": [n for n in result.recommendation.notes if "Kept edits" in n],
        "apply_skipped": result.apply_skipped,
        "branch": result.session.branch if result.session else None,
        "commit": result.session.commit_sha if result.session else None,
        "worktree": str(result.session.work_root) if result.session else None,
    }


def _mapping_from_args(state: _State, args: Dict[str, Any]) -> SchemaMapping:
    raw = args["mapping"] if "mapping" in args else args
    profile = state.ensure_profile()
    requested = state.cfg.conversation_format
    proposed = raw.get("conversation_format")
    return SchemaMapping(
        dataset=state.cfg.dataset,
        canonical=CanonicalType(raw["canonical"]),
        fields=dict(raw["fields"]),
        chat_style=raw.get("chat_style", "openai"),
        conversation_format=proposed or requested,  # the plugin uses the requested one if it fits
        config=profile.config,
        split=profile.split,
        confidence=0.8,
        rationale=raw.get("rationale", "proposed by the LLM layer"),
        source="llm",
    )


def build_tools(state: _State) -> List[Any]:
    @tool(
        "inspect_dataset",
        "Columns, types, license and sample rows of the dataset, plus the deterministic heuristic candidates.",
        {"type": "object", "properties": {}},
    )
    async def inspect_dataset(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            profile = state.ensure_profile()
            cands = [c.to_dict() for c in infer_candidates(profile)]
            return _text(
                {"profile": profile.summary(max_rows=3, max_chars=400), "heuristic_candidates": cands}
            )
        except Exception as exc:
            return _text(f"{type(exc).__name__}: {exc}", is_error=True)

    @tool(
        "evaluate_mapping",
        "Run every check and the generated unit tests for a proposed schema mapping against the target "
        "backend/stage. Nothing is committed. Returns failing/warning checks only.",
        {"type": "object", "properties": {"mapping": MAPPING_SCHEMA}, "required": ["mapping"]},
    )
    async def evaluate_mapping(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            mapping = _mapping_from_args(state, args)
            result = await asyncio.to_thread(run, state.run_cfg(mapping, apply=False), state.ensure_profile())
            state.last = result
            return _text(_brief(result))
        except Exception as exc:
            return _text(f"{type(exc).__name__}: {exc}", is_error=True)

    @tool(
        "open_branch",
        "Create the new local git branch (in a separate worktree) where all Primus changes will be made. "
        "Only available when the user enabled --apply. Returns the worktree path you may edit under.",
        {"type": "object", "properties": {"reason": {"type": "string"}}},
    )
    async def open_branch(args: Dict[str, Any]) -> Dict[str, Any]:
        if not state.cfg.apply:
            return _text(
                "Branch changes are disabled (the user did not pass --apply). Only recommend.", is_error=True
            )
        if state.session:
            return _text(
                {
                    "branch": state.session.branch,
                    "worktree": str(state.session.work_root),
                    "already_open": True,
                }
            )
        try:
            cfg = state.cfg
            state.session = gitops.start_session(
                state.original_root,
                f"{slugify(cfg.dataset)}-{cfg.backend}-{cfg.stage.value}",
                mode=cfg.git_mode,
                branch=cfg.branch,
            )
            return _text(
                {
                    "branch": state.session.branch,
                    "worktree": str(state.session.work_root),
                    "editable": list(gitops.CORE_EDITABLE),
                    "note": "Use paths under the worktree. Only the files in 'editable' (plus generated files) are allowed.",
                }
            )
        except gitops.GitError as exc:
            return _text(f"git: {exc}", is_error=True)

    def _need_branch() -> Optional[Dict[str, Any]]:
        if state.cfg.apply and not state.session:
            return _text("Branch changes are enabled: call open_branch first.", is_error=True)
        return None

    @tool(
        "scaffold_branch",
        "Write the generated glue (configs, dataset modules, recipes) and the locked unit tests onto the "
        "branch and run them there, WITHOUT committing. Files you already edited are kept, not regenerated. "
        "Also runs the backward-compat gate if you edited existing Primus code. Call after every edit.",
        {"type": "object", "properties": {"mapping": MAPPING_SCHEMA}, "required": ["mapping"]},
    )
    async def scaffold_branch(args: Dict[str, Any]) -> Dict[str, Any]:
        if not state.cfg.apply:
            return _text("Branch changes are disabled (no --apply).", is_error=True)
        if (err := _need_branch()) is not None:
            return err
        try:
            mapping = _mapping_from_args(state, args)
            cfg = dataclasses.replace(state.run_cfg(mapping, apply=True), commit=False)
            result = await asyncio.to_thread(run, cfg, state.ensure_profile())
            state.last = result
            return _text(_brief(result))
        except Exception as exc:
            return _text(f"{type(exc).__name__}: {exc}", is_error=True)

    @tool(
        "finalize",
        "Write recommendation.md / overlay.yaml and, when branch changes are enabled, re-run every check and "
        "the unit tests on the branch and commit them there (nothing is pushed). Call once, after "
        "scaffold_branch is green. The commit is refused by code if anything fails.",
        {"type": "object", "properties": {"mapping": MAPPING_SCHEMA}, "required": ["mapping"]},
    )
    async def finalize(args: Dict[str, Any]) -> Dict[str, Any]:
        if (err := _need_branch()) is not None:
            return err
        try:
            mapping = _mapping_from_args(state, args)
            result = await asyncio.to_thread(
                run, state.run_cfg(mapping, apply=state.cfg.apply), state.ensure_profile()
            )
            state.final = state.last = result
            return _text({**_brief(result), "artifacts": str(result.out_dir / "recommendation.md")})
        except Exception as exc:
            return _text(f"{type(exc).__name__}: {exc}", is_error=True)

    return [inspect_dataset, evaluate_mapping, open_branch, scaffold_branch, finalize]


def _rel_to(path: Path, roots: List[Path]) -> Optional[str]:
    for root in roots:
        try:
            return str(path.relative_to(root))
        except ValueError:
            continue
    return None


def _guard(state: _State):
    """PreToolUse hook: confine the file tools to the allow-list (enforced, not requested)."""

    async def hook(input_data: Dict[str, Any], tool_use_id: Optional[str], context: Any) -> Dict[str, Any]:
        name = input_data.get("tool_name", "")
        tin = input_data.get("tool_input", {}) or {}
        raw = tin.get("file_path") or tin.get("path") or tin.get("notebook_path")
        deny = lambda why: {  # noqa: E731
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": why,
            }
        }
        if name in ("Edit", "Write"):
            if not raw:
                return deny("missing file path")
            target = Path(raw).resolve()
            if ".git" in target.parts:
                return deny("never touch .git")
            rel = _rel_to(target, state.write_roots())
            if rel is None:
                return deny(
                    "Writes are only allowed inside the agent's branch worktree "
                    + ("(call open_branch first)." if not state.session else f"({state.session.work_root}).")
                )
            if not gitops.is_editable(rel):
                return deny(
                    f"{rel} is not editable. Allowed: {list(gitops.CORE_EDITABLE)} and generated dataset files."
                )
            return {}
        if name in ("Read", "Grep", "Glob"):
            if raw and _rel_to(Path(raw).resolve(), state.read_roots()) is None:
                return deny("reads are limited to the Primus checkout, the agent worktree and the output dir")
        return {}

    return hook


def _format_status(cfg: RunConfig, prior: Optional[RunResult]) -> str:
    """Whether the requested format exists and fits this dataset, from the checks the code already ran."""
    if prior is None:
        return "not checked yet"
    failing = [
        c
        for c in prior.checks
        if c.name in ("conversation_format_defined", "conversation_format_fits") and not c.passed
    ]
    if not failing:
        return "exists in Primus and fits this dataset: USE IT (do not create anything)."
    action = (
        "create a formatter with a NEW lowercase name on the branch (requires --apply)"
        if cfg.apply
        else "report it; --apply is off so do not create anything"
    )
    return f"not usable ({failing[0].detail}). To use it, {action}."


def _build_prompt(cfg: RunConfig, prior: Optional[RunResult], failure: Optional[str]) -> str:
    lines = [
        f"Dataset: {cfg.dataset}" + (f" (config {cfg.config})" if cfg.config else ""),
        f"Backend: {cfg.backend}   Stage: {cfg.stage.value}",
        f"Branch changes enabled (--apply): {cfg.apply}",
    ]
    if cfg.backend == "megatron" and cfg.stage is not Stage.PRETRAIN:
        existing = existing_formats(cfg.repo_root or default_repo_root())
        if existing is not None:
            lines.append(f"Conversation formats already in Primus: {', '.join(existing)}")
        if cfg.conversation_format:
            lines.append(
                f"Requested conversation_format '{cfg.conversation_format}': {_format_status(cfg, prior)}"
            )
    if cfg.tokenizer_name:
        lines.append(
            f"Target model tokenizer: {cfg.tokenizer_name} (choose the format that suits this model)"
        )
    if cfg.conversation_format:
        lines.append(
            f"The user asked for conversation_format='{cfg.conversation_format}' (create it if missing)."
        )
    if failure:
        lines.append(f"Deterministic inference failed: {failure}")
    if prior is not None:
        lines.append(
            f"Deterministic result: ok={prior.ok}, schema={prior.mapping.canonical.value} "
            f"(confidence {prior.mapping.confidence:.2f}: {prior.mapping.rationale})."
        )
        bad = [
            f"{c.name}: {c.detail}" for c in prior.checks if not c.passed and c.severity in ("error", "warn")
        ]
        if bad:
            lines.append("Failing/warning checks:\n  - " + "\n  - ".join(bad))
        if prior.apply_skipped:
            lines.append(f"Apply was skipped: {prior.apply_skipped}")
    lines.append(
        "Do the full workflow for this mode (including editing Primus on the branch when needed), "
        "finalize, then give the short summary."
        if cfg.apply
        else "Decide the schema, finalize (recommendations only), then give the short summary."
    )
    return "\n".join(lines)


TOOL_NAMES = ("inspect_dataset", "evaluate_mapping", "open_branch", "scaffold_branch", "finalize")
FILE_TOOLS = ["Read", "Grep", "Glob", "Edit", "Write"]  # no Bash / web / sub-agents


def _options_factory(state: "_State"):
    """The SDK options this agent owns: its tools, the file guard and the limits."""

    def build() -> Dict[str, Any]:
        server = create_sdk_mcp_server(SERVER, tools=build_tools(state))  # one per attempt
        return dict(
            mcp_servers={SERVER: server},
            tools=list(FILE_TOOLS),
            allowed_tools=[f"mcp__{SERVER}__{n}" for n in TOOL_NAMES] + FILE_TOOLS,
            disallowed_tools=["Bash", "WebFetch", "WebSearch", "Task", "NotebookEdit"],
            hooks={"PreToolUse": [HookMatcher(matcher="Read|Grep|Glob|Edit|Write", hooks=[_guard(state)])]},
            max_turns=MAX_TURNS,
            max_budget_usd=DEFAULT_BUDGET_USD,
            cwd=str(state.original_root),
        )

    return build


def _say(text: str) -> None:
    print(f"[agent] {text}", file=sys.stderr, flush=True)


def _show_message(message: Any) -> None:
    """Print what the model says and how the run ended."""
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock) and block.text.strip():
                print(f"[agent] {block.text.strip()}", file=sys.stderr)
    elif isinstance(message, ResultMessage):
        cost = f"${message.total_cost_usd:.3f}" if message.total_cost_usd is not None else "n/a"
        print(
            f"[agent] done: turns={message.num_turns} cost={cost} error={message.is_error}", file=sys.stderr
        )


async def run_agent(
    cfg: RunConfig,
    prior: Optional[RunResult] = None,
    failure: Optional[str] = None,
    model: Optional[str] = None,
    verbose: bool = True,
) -> Optional[RunResult]:
    """Run the LLM once; the result is whatever ``finalize`` left in the state.

    A failed run raises: the CLI could not start or be reached, or the SDK ended with an error result.
    ``run_agent_sync`` reports the error and keeps the deterministic result.
    """
    state = _State(cfg, prior)
    options = ClaudeAgentOptions(**_options_factory(state)(), system_prompt=SYSTEM_PROMPT, model=model)
    async for message in query(prompt=_build_prompt(cfg, prior, failure), options=options):
        if verbose:
            _show_message(message)
        if isinstance(message, ResultMessage) and message.is_error:
            raise RuntimeError(f"the agent ended with an error result ({message.subtype})")
    return state.final


def run_agent_sync(
    cfg: RunConfig,
    prior: Optional[RunResult] = None,
    failure: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[RunResult]:
    """Run the LLM layer; ``None`` means it could not run (the caller decides what that implies)."""
    # Fail fast: the CLI retries a bad gateway for minutes; one direct request says what is wrong in seconds.
    apply_settings_env()
    try:
        host = check_gateway()
    except LLMUnavailable as exc:
        print(f"note: LLM layer unavailable: {exc}", file=sys.stderr)
        return None
    if host:
        _say(f"gateway {host} reachable")
    try:
        return asyncio.run(run_agent(cfg, prior, failure, model))
    except Exception as exc:  # CLI missing, not logged in, startup timeout, rejected requests, budget ...
        print(
            f"note: LLM layer failed ({type(exc).__name__}: {exc}); keeping the deterministic result",
            file=sys.stderr,
        )
        return None
