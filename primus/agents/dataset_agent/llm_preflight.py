###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fail-fast checks before the Claude CLI is started.

The Claude CLI retries a rejected or unreachable gateway for minutes, which the SDK reports as the
opaque ``Control request timeout: initialize``. One direct HTTP request (a few seconds) finds the
same problems and says what is wrong. The approach follows ``tools/dataset_agent/claude_backend.py``
on the ``feat/Kailash/dataset_agent`` branch.

Claude Code lets the ``env`` block of ``~/.claude/settings.json`` override the shell, so that block is
applied to this process first: the check then tests exactly the gateway/key/headers the CLI will use.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Optional

DEFAULT_MODEL = "claude-sonnet-4-5"
CHECK_TIMEOUT_S = 15.0


class LLMUnavailable(RuntimeError):
    """The LLM gateway cannot be used right now; the message says why and what to do."""


def settings_path() -> Path:
    return Path.home() / ".claude" / "settings.json"


def settings_env() -> Dict[str, str]:
    """The ``env`` block of the user's Claude settings (empty if missing or unreadable)."""
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    env = data.get("env") if isinstance(data, dict) else None
    return {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else {}


def apply_settings_env() -> Dict[str, str]:
    """Make this process see what the CLI will see (settings override the shell). Returns what was applied."""
    env = settings_env()
    os.environ.update(env)
    return env


def custom_headers() -> Dict[str, str]:
    headers: Dict[str, str] = {}
    for line in os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines():
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        if name.strip():
            headers[name.strip()] = value.strip()
    return headers


def messages_url() -> Optional[str]:
    """``<base>/v1/messages`` for the configured gateway, or ``None`` when no gateway is configured."""
    base = os.environ.get("ANTHROPIC_BASE_URL", "").strip().rstrip("/")
    if not base:
        return None
    for suffix in ("/v1/messages", "/v1"):  # the CLI appends /v1/messages itself
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base + "/v1/messages"


def probe_model() -> str:
    model = os.environ.get("ANTHROPIC_DEFAULT_SONNET_MODEL", "").strip() or DEFAULT_MODEL
    return model.split("[", 1)[0]  # "claude-x[1m]" is a Claude Code alias, not a wire model name


def _explain(status: int, detail: str, host: str) -> Optional[str]:
    low = detail.lower()
    if status in (401, 403):
        hint = (
            " The gateway wants the APIM subscription key in ANTHROPIC_CUSTOM_HEADERS "
            "(e.g. 'Ocp-Apim-Subscription-Key: <key>'); ANTHROPIC_API_KEY is not that header."
            if "subscription" in low
            else " Check ANTHROPIC_API_KEY / ANTHROPIC_CUSTOM_HEADERS in the env block of ~/.claude/settings.json."
        )
        return f"{host} rejected the credentials (HTTP {status}).{hint}"
    if status == 404:
        return f"{host} has no /v1/messages endpoint (HTTP 404): check ANTHROPIC_BASE_URL in ~/.claude/settings.json."
    if status == 429 or status >= 500:
        return f"{host} is not accepting requests right now (HTTP {status}); try again shortly."
    return None  # 2xx, or 400 (e.g. unknown model name): the gateway is reachable and the key was accepted


def check_gateway(timeout: float = CHECK_TIMEOUT_S) -> Optional[str]:
    """Verify the configured gateway answers and accepts the credentials. Returns its host, or ``None``.

    Does nothing (returns ``None``) when no ``ANTHROPIC_BASE_URL`` is configured, e.g. a plain ``claude login``.
    Raises ``LLMUnavailable`` with an actionable message otherwise.
    """
    url = messages_url()
    if url is None:
        return None
    host = urllib.parse.urlsplit(url).netloc
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or ""
    headers = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
    if key:
        headers["x-api-key"] = key
        headers["authorization"] = f"Bearer {key}"
    headers.update(custom_headers())
    body = json.dumps(
        {"model": probe_model(), "max_tokens": 1, "messages": [{"role": "user", "content": "OK"}]}
    ).encode()
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read(200)
    except urllib.error.HTTPError as exc:
        reason = _explain(exc.code, exc.read().decode("utf-8", errors="replace"), host)
        if reason:
            raise LLMUnavailable(reason) from exc
    except Exception as exc:  # DNS, refused, timeout, TLS ...
        raise LLMUnavailable(
            f"could not reach {host} within {timeout:.0f}s ({type(exc).__name__}: {exc}); check the network/VPN."
        ) from exc
    return host
