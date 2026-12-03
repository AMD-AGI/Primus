###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the agent hands to the SDK, and how a failed run is reported."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("yaml")
pytest.importorskip("claude_agent_sdk")

from primus.agents.dataset_agent import agent  # noqa: E402
from primus.agents.dataset_agent.canonical import Stage  # noqa: E402
from primus.agents.dataset_agent.pipeline import RunConfig  # noqa: E402


def _cfg():
    return RunConfig(dataset="x", backend="megatron", stage=Stage.SFT, apply=False)


class FakeQuery:
    """Stands in for ``claude_agent_sdk.query``: records the call and streams the scripted messages."""

    calls = []
    messages = []
    error = None

    def __call__(self, prompt, options):
        FakeQuery.calls.append((prompt, options))
        return self._stream()

    async def _stream(self):
        for message in FakeQuery.messages:
            yield message
        if FakeQuery.error:
            raise FakeQuery.error


@pytest.fixture(autouse=True)
def _fake_query(monkeypatch):
    FakeQuery.calls, FakeQuery.messages, FakeQuery.error = [], [], None
    monkeypatch.setattr(agent, "query", FakeQuery())


def _result(is_error=False, subtype="success"):
    return agent.ResultMessage(
        subtype=subtype,
        duration_ms=1,
        duration_api_ms=1,
        is_error=is_error,
        num_turns=1,
        session_id="s",
        total_cost_usd=0.0,
    )


def test_the_agent_hands_the_sdk_its_prompt_tools_hook_and_limits():
    assert asyncio.run(agent.run_agent(_cfg(), model="sonnet", verbose=False)) is None  # nothing finalized
    prompt, options = FakeQuery.calls[0]
    assert options.model == "sonnet" and "x" in prompt
    assert options.system_prompt == agent.SYSTEM_PROMPT
    assert set(options.mcp_servers) == {agent.SERVER}
    assert f"mcp__{agent.SERVER}__finalize" in options.allowed_tools
    assert "Bash" in options.disallowed_tools and "Bash" not in options.allowed_tools
    assert options.hooks["PreToolUse"] and options.max_turns == agent.MAX_TURNS
    assert options.max_budget_usd == agent.DEFAULT_BUDGET_USD


def test_each_run_gets_its_own_tool_server():
    asyncio.run(agent.run_agent(_cfg(), verbose=False))
    asyncio.run(agent.run_agent(_cfg(), verbose=False))
    first, second = (options.mcp_servers[agent.SERVER] for _, options in FakeQuery.calls)
    assert first is not second


def test_an_error_result_is_raised(monkeypatch):
    FakeQuery.messages = [_result(is_error=True, subtype="error_max_turns")]
    with pytest.raises(RuntimeError, match="error_max_turns"):
        asyncio.run(agent.run_agent(_cfg(), verbose=False))


def test_a_failed_run_is_reported_and_leaves_the_deterministic_result(monkeypatch, capsys):
    monkeypatch.setattr(agent, "check_gateway", lambda: "gw.example")
    FakeQuery.error = RuntimeError("Claude Code not found")
    assert agent.run_agent_sync(_cfg()) is None
    err = capsys.readouterr().err
    assert "gateway gw.example reachable" in err
    assert "LLM layer failed (RuntimeError: Claude Code not found)" in err
    assert "keeping the deterministic result" in err
