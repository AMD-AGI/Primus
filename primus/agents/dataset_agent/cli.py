###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CLI: ``python -m primus.agents.dataset_agent --dataset <hf_id> --backend <b> --stage <s>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from primus.agents.dataset_agent.backends import available_backends
from primus.agents.dataset_agent.canonical import SchemaMapping, Stage
from primus.agents.dataset_agent.pipeline import (
    NoSchemaError,
    RunConfig,
    RunResult,
    run,
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m primus.agents.dataset_agent",
        description="Onboard a Hugging Face dataset onto a Primus backend: infer + validate the schema, "
        "generate backend glue and unit tests, and recommend how to run it. "
        "Changes to Primus are only ever made on a new local git branch (the default; --dry-run skips it).",
    )
    p.add_argument("--dataset", required=True, help="Hugging Face dataset id (or a local .json/.jsonl path)")
    p.add_argument("--backend", required=True, help=f"one of {available_backends()}")
    p.add_argument("--stage", required=True, help="pretrain | sft | lora   ('posttrain' is accepted as sft)")
    p.add_argument("--config", help="HF dataset config / subset name")
    p.add_argument("--split", help="split to sample (default: train)")
    p.add_argument(
        "--n-rows", type=int, default=200, help="rows streamed for inspection/validation (default 200)"
    )
    p.add_argument("--seq-length", type=int, default=4096, help="sequence length used for token statistics")
    p.add_argument(
        "--tokenizer", help="HF tokenizer id (the model's) for token-length stats and config values"
    )
    p.add_argument(
        "--out",
        type=Path,
        help="artifact directory (default: output/dataset_agent/<dataset>/<backend>-<stage>)",
    )
    p.add_argument(
        "--conversation-format",
        metavar="NAME",
        help="prompt/conversation format to render samples with (Megatron SFT: alpaca, chatml, messages, squad). "
        "A name Primus does not have yet is created on the branch by the LLM layer.",
    )
    p.add_argument("--mapping", type=Path, help="JSON SchemaMapping to use instead of inferring one")
    p.add_argument(
        "--llm",
        choices=["auto", "off", "on"],
        default="on",
        help="on (default): the LLM (Claude Agent SDK) authors the change - schema decision, edits to Primus on the "
        "branch - and code verifies it; auto: LLM only when inference is ambiguous or checks fail; "
        "off: deterministic only (no LLM, offline/CI)",
    )
    p.add_argument("--model", help="Claude model for the LLM layer (default: SDK default)")

    g = p.add_argument_group("materialize")
    g.add_argument("--materialize", action="store_true", help="stream the full split to canonical jsonl")
    g.add_argument("--materialize-out", type=Path, help="jsonl output path")
    g.add_argument("--max-rows", type=int, help="cap rows when materializing")

    g = p.add_argument_group("git (changes to Primus are made on a NEW LOCAL BRANCH only; nothing is pushed)")
    g.add_argument(
        "--apply",
        dest="apply",
        action="store_true",
        default=True,
        help="(default) add generated files + tests to Primus on a new branch and commit",
    )
    g.add_argument(
        "--dry-run",
        dest="apply",
        action="store_false",
        help="recommendation only: do not create a branch or touch Primus",
    )
    g.add_argument("--branch", help="new branch name (default: dataset-agent/<dataset>-<backend>-<stage>)")
    g.add_argument(
        "--in-place",
        action="store_true",
        help="check the branch out in this checkout instead of a worktree (needs a clean tree)",
    )
    g.add_argument("--no-commit", action="store_true", help="write files on the branch but do not commit")
    g.add_argument(
        "--repo",
        type=Path,
        help="Primus checkout to read from / branch (default: the repo containing this module)",
    )

    g = p.add_argument_group("megatron-bridge")
    g.add_argument(
        "--bridge-base-recipe",
        default=None,
        help="upstream recipe module the generated recipe wraps (default llama.llama3)",
    )
    g.add_argument(
        "--bridge-base-flavor",
        default=None,
        help="upstream finetune flavor (default llama3_8b_finetune_config)",
    )
    g.add_argument(
        "--bridge-pretrain-flavor",
        default=None,
        help="Bridge pretrain flavor (default qwen3_8b_pretrain_config)",
    )
    p.add_argument(
        "--json", action="store_true", help="print the machine-readable report instead of the summary"
    )
    return p.parse_args(argv)


def _config_from_args(ns: argparse.Namespace) -> RunConfig:
    options = {
        k: v
        for k, v in {
            "bridge_base_recipe": ns.bridge_base_recipe,
            "bridge_base_flavor": ns.bridge_base_flavor,
            "bridge_pretrain_flavor": ns.bridge_pretrain_flavor,
        }.items()
        if v
    }
    mapping = None
    if ns.mapping:
        mapping = SchemaMapping.from_json(Path(ns.mapping).read_text(encoding="utf-8"))
        mapping.source = "user"
    return RunConfig(
        dataset=ns.dataset,
        backend=ns.backend,
        stage=Stage.parse(ns.stage),
        config=ns.config,
        split=ns.split,
        n_rows=ns.n_rows,
        seq_length=ns.seq_length,
        tokenizer_name=ns.tokenizer,
        out_dir=ns.out,
        repo_root=ns.repo,
        mapping=mapping,
        conversation_format=ns.conversation_format,
        materialize=ns.materialize,
        materialize_out=ns.materialize_out,
        max_rows=ns.max_rows,
        apply=ns.apply,
        branch=ns.branch,
        git_mode="in-place" if ns.in_place else "worktree",
        commit=not ns.no_commit,
        options=options,
    )


def _print_summary(result: RunResult) -> None:
    rec, m = result.recommendation, result.mapping
    print(f"\n{result.dataset} -> {rec.backend}/{rec.stage.value}: {rec.summary}")
    print(f"  schema: {m.canonical.value} (confidence {m.confidence:.2f}, {m.source}): {m.rationale}")
    for c in result.checks:
        tag = "PASS" if c.passed else ("FAIL" if c.severity == "error" else "WARN")
        if c.severity == "info" and c.passed:
            tag = "info"
        print(f"  [{tag:4}] {c.name}: {c.detail}")
    if result.test_report:
        print(f"  unit tests: {result.test_report['status']} ({result.test_report['path']})")
    for w in rec.warnings:
        print(f"  ! {w}")
    if result.session:
        print("\ngit:\n  " + result.session.describe().replace("\n", "\n  "))
    elif result.apply_skipped:
        print(f"\nnot applied: {result.apply_skipped}")
    print(f"\nartifacts: {result.out_dir}/recommendation.md")


def main(argv: Optional[List[str]] = None) -> int:
    ns = _parse_args(argv)
    try:
        cfg = _config_from_args(ns)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    use_llm = ns.llm != "off"
    if cfg.apply and not use_llm:
        print("note: --llm off: applying deterministically (no LLM authoring/review)", file=sys.stderr)

    # Deterministic pre-pass. When the LLM is in charge it must NOT apply: it only produces the hints
    # (heuristic schema, check results) the LLM starts from; the LLM's tools do the real apply.
    import dataclasses

    pre_cfg = dataclasses.replace(cfg, apply=False) if use_llm else cfg
    result: Optional[RunResult] = None
    failure: Optional[str] = None
    try:
        result = run(pre_cfg)
    except NoSchemaError as exc:
        failure = str(exc)
    except Exception as exc:  # network, gated dataset, bad backend name, ...
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    needs_llm = (
        ns.llm == "on"
        or failure is not None
        or (result is not None and result.recommendation.supported and (not result.ok or result.needs_review))
    )
    llm_ran = False
    if use_llm and needs_llm:
        if result is not None and not result.recommendation.supported:
            pass  # unsupported backend/stage combination: nothing for the LLM to author
        else:
            try:
                from primus.agents.dataset_agent.agent import run_agent_sync
            except ImportError as exc:
                if ns.llm == "on":
                    print(
                        f"error: LLM layer unavailable ({exc}); pip install claude-agent-sdk, or pass --llm off",
                        file=sys.stderr,
                    )
                    return 2
                print(f"note: LLM layer unavailable ({exc}); continuing deterministically", file=sys.stderr)
            else:
                llm_result = run_agent_sync(cfg, prior=result, failure=failure, model=ns.model)
                if llm_result is None and ns.llm == "on" and cfg.apply:
                    print(
                        "error: the LLM layer did not finish, so nothing was applied. Fix the error above or rerun "
                        "with --llm off to apply deterministically.",
                        file=sys.stderr,
                    )
                    return 1
                result = llm_result or result
                failure = None if llm_result else failure
                llm_ran = llm_result is not None

    if cfg.apply and use_llm and not llm_ran and failure is None:
        # auto mode and the LLM was not needed (or unavailable): apply deterministically
        try:
            result = run(cfg)
        except Exception as exc:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    if result is None:
        print(f"error: {failure}", file=sys.stderr)
        return 2
    if ns.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
    else:
        _print_summary(result)
    return 0 if result.ok and not (cfg.apply and result.apply_skipped) else 1


if __name__ == "__main__":
    sys.exit(main())
