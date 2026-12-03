###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The LLM preflight must fail fast with an actionable message instead of letting the CLI hang."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from primus.agents.dataset_agent import llm_preflight as pf


class _Gateway:
    """A fake /v1/messages gateway that records what it received."""

    def __init__(self, status=200, body=b"{}"):
        self.status, self.body, self.seen = status, body, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("content-length", 0))
                headers = {k.lower(): v for k, v in self.headers.items()}  # header names are case-insensitive
                outer.seen.append((self.path, headers, json.loads(self.rfile.read(length))))
                self.send_response(outer.status)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(outer.body)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def gateway(monkeypatch):
    made = []

    def make(status=200, body=b"{}", base_suffix=""):
        gw = _Gateway(status, body)
        made.append(gw)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", gw.url + base_suffix)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k-secret")
        monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
        return gw

    yield make
    for gw in made:
        gw.close()


def test_reachable_gateway_passes_and_sends_key_headers_and_a_tiny_request(gateway, monkeypatch):
    gw = gateway(200)
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Ocp-Apim-Subscription-Key: sub-123\nX-Other: 1")
    monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-5[1m]")
    assert pf.check_gateway(timeout=5).startswith("127.0.0.1")
    path, headers, body = gw.seen[0]
    assert path == "/v1/messages"
    assert headers["x-api-key"] == "k-secret" and headers["ocp-apim-subscription-key"] == "sub-123"
    assert body["max_tokens"] == 1 and body["model"] == "claude-sonnet-5"  # "[1m]" alias stripped


@pytest.mark.parametrize("suffix", ["/v1", "/v1/", "/v1/messages", "/"])
def test_base_url_tail_is_normalised_like_the_cli_does(gateway, suffix):
    gw = gateway(200, base_suffix=suffix)
    pf.check_gateway(timeout=5)
    assert gw.seen[0][0] == "/v1/messages"


def test_missing_subscription_key_is_explained(gateway):
    gateway(401, b'{"message": "Access denied due to missing subscription key"}')
    with pytest.raises(
        pf.LLMUnavailable, match="HTTP 401.*ANTHROPIC_CUSTOM_HEADERS.*Ocp-Apim-Subscription-Key"
    ):
        pf.check_gateway(timeout=5)


def test_other_auth_failures_point_at_the_settings_file(gateway):
    gateway(403, b"{}")
    with pytest.raises(pf.LLMUnavailable, match=r"HTTP 403.*settings\.json"):
        pf.check_gateway(timeout=5)


@pytest.mark.parametrize("status", [404, 429, 503])
def test_wrong_endpoint_and_overloaded_gateways_fail_fast(gateway, status):
    gateway(status, b"{}")
    with pytest.raises(pf.LLMUnavailable, match=f"HTTP {status}"):
        pf.check_gateway(timeout=5)


def test_a_400_means_reachable_and_authenticated(gateway):
    gateway(400, b'{"error": "unknown model"}')
    assert pf.check_gateway(timeout=5)  # model-name mismatches must not block the run


def test_unreachable_gateway_fails_within_the_timeout(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    with pytest.raises(pf.LLMUnavailable, match="could not reach 127.0.0.1:9"):
        pf.check_gateway(timeout=3)


def test_no_gateway_configured_means_nothing_to_check(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    assert pf.check_gateway() is None  # e.g. a plain `claude login`


def test_settings_env_overrides_the_shell_and_is_read_from_the_users_home(tmp_path, monkeypatch):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://from-settings.example", "N": 3}, "theme": "auto"})
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://from-shell.example")
    applied = pf.apply_settings_env()
    assert applied == {"ANTHROPIC_BASE_URL": "http://from-settings.example", "N": "3"}
    assert pf.messages_url() == "http://from-settings.example/v1/messages"


def test_missing_or_broken_settings_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert pf.settings_env() == {}
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text("{not json")
    assert pf.settings_env() == {}


def test_agent_fails_fast_when_the_gateway_is_rejected(gateway, monkeypatch, capsys, tmp_path):
    pytest.importorskip("claude_agent_sdk")
    from primus.agents.dataset_agent import agent
    from primus.agents.dataset_agent.canonical import Stage
    from primus.agents.dataset_agent.pipeline import RunConfig

    gateway(401, b'{"message": "missing subscription key"}')
    monkeypatch.setenv("HOME", str(tmp_path))  # no settings file: the env above is what counts
    called = []
    monkeypatch.setattr(agent, "run_agent", lambda *a, **k: called.append(1))
    result = agent.run_agent_sync(RunConfig(dataset="x", backend="megatron", stage=Stage.SFT))
    assert result is None and not called  # the CLI was never started
    assert "LLM layer unavailable" in capsys.readouterr().err
