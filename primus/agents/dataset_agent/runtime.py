###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dependency-free row normalization shared by the agent and generated code.

This file is the single source of truth for turning a raw dataset row into a
*canonical* sample. It is deliberately pure Python (stdlib only) because its
source text is embedded verbatim into the code the agent generates for a
backend (TorchTitan ``sample_processor``, Megatron-Bridge ``process_example_fn``)
so generated modules never import ``primus.agents.dataset_agent`` at train time.

Canonical samples:

* ``text``        -> ``{"text": str}``
* ``instruction`` -> ``{"instruction": str, "output": str, "input"?: str, "system"?: str}``
* ``chat``        -> ``{"messages": [{"role": str, "content": str}, ...]}``
"""

ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "prompter": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "chatgpt": "assistant",
    "model": "assistant",
    "tool": "tool",
    "function": "tool",
}


def get_path(row, path):
    """Resolve a dotted path such as ``answers.text.0`` inside nested dict/list data."""
    cur = row
    for seg in str(path).split("."):
        if isinstance(cur, dict):
            if seg not in cur:
                return None
            cur = cur[seg]
        elif isinstance(cur, (list, tuple)):
            if not seg.lstrip("-").isdigit():
                return None
            idx = int(seg)
            if not -len(cur) <= idx < len(cur):
                return None
            cur = cur[idx]
        else:
            return None
    return cur


def to_text(value):
    """Coerce a value to ``str``; lists of strings / content parts are joined."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(to_text(item["text"]))
            else:
                parts.append(to_text(item))
        return "\n".join(p for p in parts if p)
    return str(value)


def normalize_messages(raw, chat_style="openai"):
    """Normalize OpenAI (``role``/``content``) or ShareGPT (``from``/``value``) turns."""
    if not isinstance(raw, (list, tuple)):
        return None
    out = []
    for turn in raw:
        if not isinstance(turn, dict):
            return None
        if chat_style == "sharegpt":
            role, content = turn.get("from", turn.get("role")), turn.get("value", turn.get("content"))
        else:
            role, content = turn.get("role", turn.get("from")), turn.get("content", turn.get("value"))
        role = ROLE_MAP.get(str(role).strip().lower(), str(role).strip().lower())
        out.append({"role": role, "content": to_text(content)})
    return out


def normalize_row(row, canonical, fields, chat_style="openai"):
    """Map one raw row to a canonical sample, or ``None`` if a required field is missing."""
    if canonical == "text":
        value = get_path(row, fields["text"])
        return None if value is None else {"text": to_text(value)}

    if canonical == "instruction":
        instruction = get_path(row, fields["instruction"])
        output = get_path(row, fields["output"])
        if instruction is None or output is None:
            return None
        sample = {"instruction": to_text(instruction), "output": to_text(output)}
        for optional in ("input", "system"):
            if optional in fields:
                value = to_text(get_path(row, fields[optional]))
                if value:
                    sample[optional] = value
        return sample

    if canonical == "chat":
        messages = normalize_messages(get_path(row, fields["messages"]), chat_style)
        return None if messages is None else {"messages": messages}

    raise ValueError("unknown canonical type: %r" % (canonical,))


def flatten_to_text(sample, canonical):
    """Render a canonical sample as plain text (for pretraining on non-text data)."""
    if canonical == "text":
        return sample["text"]
    if canonical == "instruction":
        parts = []
        if sample.get("system"):
            parts.append(sample["system"])
        parts.append(sample["instruction"])
        if sample.get("input"):
            parts.append(sample["input"])
        parts.append(sample["output"])
        return "\n\n".join(parts)
    if canonical == "chat":
        return "\n\n".join("%s: %s" % (m["role"], m["content"]) for m in sample["messages"])
    raise ValueError("unknown canonical type: %r" % (canonical,))
