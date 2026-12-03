###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Conversation format rule: use a requested format if it exists AND fits the dataset; otherwise create one."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from primus.agents.dataset_agent import agent  # noqa: E402
from primus.agents.dataset_agent.backends.megatron import choose_format, fit_problems  # noqa: E402
from primus.agents.dataset_agent.canonical import Stage  # noqa: E402
from primus.agents.dataset_agent.checks import CheckResult  # noqa: E402
from primus.agents.dataset_agent.pipeline import RunConfig  # noqa: E402
from primus.agents.dataset_agent.primus_sft import existing_formats, load_sft_api  # noqa: E402

REAL_ROOT = Path(__file__).resolve().parents[3]
API = load_sft_api(REAL_ROOT)

# canonical instruction rows (what the normalizer produces for an alpaca-style dataset)
INSTRUCTION_ROWS = [
    {"instruction": f"Please explain concept number {i} in one sentence.", "output": f"Concept {i}."}
    for i in range(20)
]
# canonical multi-turn chat rows
CHAT_ROWS = [
    {
        "messages": [
            {"role": "user", "content": f"A reasonably long question number {i}?"},
            {"role": "assistant", "content": f"First answer {i}."},
            {"role": "user", "content": f"A follow-up question number {i}?"},
            {"role": "assistant", "content": f"Second answer {i}."},
        ]
    }
    for i in range(20)
]


def test_existing_formats_come_from_the_checkout():
    formats = existing_formats(REAL_ROOT)
    assert formats is not None and {"alpaca", "chatml", "messages", "squad"} <= set(formats)


# ----------------------------------------------------------------- requested format
def test_requested_format_that_exists_and_fits_is_used():
    assert choose_format(API, INSTRUCTION_ROWS, "chatml", None, "alpaca") == "chatml"


def test_requested_format_that_exists_and_fits_beats_the_llm_proposal():
    assert choose_format(API, INSTRUCTION_ROWS, "chatml", "nonexistent_fmt", "alpaca") == "chatml"


def test_requested_format_that_does_not_fit_is_not_silently_replaced_by_another_existing_one():
    # alpaca exists but cannot keep multi-turn chat: it must not be swapped for messages behind the user's back
    assert choose_format(API, CHAT_ROWS, "alpaca", None, "messages") == "alpaca"
    problems = fit_problems(API, CHAT_ROWS, "alpaca")
    assert problems and "multi-turn" in problems[0]


def test_requested_format_that_does_not_fit_is_replaced_by_the_new_formatter_the_llm_creates():
    assert choose_format(API, CHAT_ROWS, "alpaca", "chat_alpaca_v2", "messages") == "chat_alpaca_v2"


def test_requested_format_that_is_missing_is_the_one_to_create():
    assert choose_format(API, INSTRUCTION_ROWS, "nonexistent_fmt", None, "alpaca") == "nonexistent_fmt"
    assert fit_problems(API, INSTRUCTION_ROWS, "nonexistent_fmt")  # not registered -> cannot fit


def test_a_format_that_fits_chat_data_is_accepted():
    assert fit_problems(API, CHAT_ROWS, "messages") == []


# ------------------------------------------------------------------- no request
def test_without_a_request_the_shape_default_is_used_when_it_fits():
    assert choose_format(API, INSTRUCTION_ROWS, None, None, "alpaca") == "alpaca"
    assert choose_format(API, CHAT_ROWS, None, None, "messages") == "messages"


def test_without_a_request_an_existing_format_that_fits_is_picked_when_the_default_does_not():
    # chat data with a single-turn default: the code finds an existing multi-turn format instead
    chosen = choose_format(API, CHAT_ROWS, None, None, "alpaca")
    assert chosen in ("openai", "messages")  # the two names of the same multi-turn formatter
    assert fit_problems(API, CHAT_ROWS, chosen) == []


def test_without_a_request_the_llm_proposal_is_used():
    assert choose_format(API, INSTRUCTION_ROWS, None, "chatml", "alpaca") == "chatml"


# --------------------------------------------------------------- mapping + prompt
def _state(requested=None, apply=True):
    cfg = RunConfig(
        dataset="tatsu-lab/alpaca",
        backend="megatron",
        stage=Stage.SFT,
        conversation_format=requested,
        apply=apply,
        repo_root=REAL_ROOT,
    )
    state = agent._State(cfg, prior=None)
    state.profile = types.SimpleNamespace(config=None, split="train")  # no network in unit tests
    return state


BASE_ARGS = {"canonical": "instruction", "fields": {"instruction": "instruction", "output": "output"}}


def test_mapping_keeps_the_requested_format_when_the_llm_says_nothing():
    assert agent._mapping_from_args(_state("chatml"), {**BASE_ARGS}).conversation_format == "chatml"


def test_mapping_keeps_the_llm_proposal_for_a_new_format():
    mapping = agent._mapping_from_args(
        _state("chatml"), {**BASE_ARGS, "conversation_format": "chat_alpaca_v2"}
    )
    assert mapping.conversation_format == "chat_alpaca_v2"  # the plugin decides which one is used


def _status(detail_failing: bool):
    checks = (
        [CheckResult("conversation_format_fits", False, "does not fit", "error")]
        if detail_failing
        else [CheckResult("conversation_format_fits", True, "fits", "info")]
    )
    return types.SimpleNamespace(checks=checks)


def test_prompt_status_says_use_it_when_the_requested_format_fits():
    cfg = RunConfig(
        dataset="x", backend="megatron", stage=Stage.SFT, conversation_format="chatml", apply=True
    )
    assert "USE IT" in agent._format_status(cfg, _status(False))


def test_prompt_status_asks_for_a_new_formatter_only_with_apply():
    cfg = RunConfig(
        dataset="x", backend="megatron", stage=Stage.SFT, conversation_format="chatml", apply=True
    )
    assert "NEW lowercase name on the branch" in agent._format_status(cfg, _status(True))
    cfg.apply = False
    assert "do not create anything" in agent._format_status(cfg, _status(True))


def test_a_format_that_drops_a_field_does_not_fit():
    # squad has no system channel: a sample with a system prompt would silently lose it
    rows = [
        {
            "instruction": f"Question number {i} about the topic?",
            "output": f"Answer {i}.",
            "system": "Be brief.",
        }
        for i in range(20)
    ]
    problems = fit_problems(API, rows, "squad")
    assert problems and "drops text" in problems[0]
    assert fit_problems(API, rows, "chatml") == []  # chatml keeps the system prompt
