###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Canonical schema types and the dataset -> canonical ``SchemaMapping``.

The agent never maps a dataset straight to a backend. It first maps it to one
of a few canonical shapes; each backend plugin then only needs to know how to
consume those shapes. Adding a backend therefore never touches this module.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, Iterable, Iterator, List, Optional

from primus.agents.dataset_agent import runtime


class CanonicalType(str, Enum):
    TEXT = "text"
    INSTRUCTION = "instruction"
    CHAT = "chat"


class Stage(str, Enum):
    PRETRAIN = "pretrain"
    SFT = "sft"
    LORA = "lora"

    @classmethod
    def parse(cls, value: str) -> "Stage":
        value = value.strip().lower()
        if value in {"posttrain", "post-train", "post_train", "finetune"}:
            return cls.SFT
        if value in {"prettrain", "pre-train", "pre_train"}:
            return cls.PRETRAIN
        return cls(value)

    @property
    def is_posttrain(self) -> bool:
        return self in (Stage.SFT, Stage.LORA)


FORMAT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

REQUIRED_FIELDS = {
    CanonicalType.TEXT: ("text",),
    CanonicalType.INSTRUCTION: ("instruction", "output"),
    CanonicalType.CHAT: ("messages",),
}
OPTIONAL_FIELDS = {
    CanonicalType.TEXT: (),
    CanonicalType.INSTRUCTION: ("input", "system"),
    CanonicalType.CHAT: (),
}


@dataclass
class SchemaMapping:
    """How raw dataset columns map onto a canonical sample."""

    dataset: str
    canonical: CanonicalType
    fields: Dict[str, str]
    chat_style: str = "openai"  # "openai" (role/content) or "sharegpt" (from/value)
    config: Optional[str] = None
    split: str = "train"
    confidence: float = 0.0
    rationale: str = ""
    source: str = "heuristic"  # "heuristic" | "llm" | "user"
    # Prompt/conversation format the backend should render samples with (Megatron SFT:
    # sft_conversation_format). ``None`` = let the backend plugin pick from the data shape. A name
    # the backend does not know yet is allowed: the checks fail until the format is added to Primus.
    conversation_format: Optional[str] = None

    def __post_init__(self) -> None:
        self.canonical = CanonicalType(self.canonical)
        self.validate()

    def validate(self) -> None:
        missing = [f for f in REQUIRED_FIELDS[self.canonical] if not self.fields.get(f)]
        if missing:
            raise ValueError(f"mapping for '{self.canonical.value}' is missing fields: {missing}")
        allowed = set(REQUIRED_FIELDS[self.canonical]) | set(OPTIONAL_FIELDS[self.canonical])
        unknown = sorted(set(self.fields) - allowed)
        if unknown:
            raise ValueError(f"mapping for '{self.canonical.value}' has unknown fields: {unknown}")
        if self.chat_style not in ("openai", "sharegpt"):
            raise ValueError(f"chat_style must be 'openai' or 'sharegpt', got {self.chat_style!r}")
        if self.conversation_format is not None and not FORMAT_NAME_RE.match(self.conversation_format):
            raise ValueError(
                f"conversation_format must match {FORMAT_NAME_RE.pattern} (lowercase identifier), "
                f"got {self.conversation_format!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["canonical"] = self.canonical.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SchemaMapping":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls, text: str) -> "SchemaMapping":
        return cls.from_dict(json.loads(text))

    def identity(self) -> "SchemaMapping":
        """Mapping that is the identity on already-canonical samples."""
        names = REQUIRED_FIELDS[self.canonical] + OPTIONAL_FIELDS[self.canonical]
        return SchemaMapping(
            dataset=self.dataset,
            canonical=self.canonical,
            fields={name: name for name in names},
            chat_style="openai",
            source="identity",
        )


def normalize(row: Dict[str, Any], mapping: SchemaMapping) -> Optional[Dict[str, Any]]:
    return runtime.normalize_row(row, mapping.canonical.value, mapping.fields, mapping.chat_style)


def normalize_rows(rows: Iterable[Dict[str, Any]], mapping: SchemaMapping) -> List[Optional[Dict[str, Any]]]:
    return [normalize(r, mapping) for r in rows]


def iter_canonical(rows: Iterable[Dict[str, Any]], mapping: SchemaMapping) -> Iterator[Dict[str, Any]]:
    for row in rows:
        sample = normalize(row, mapping)
        if sample is not None:
            yield sample


def flatten_to_text(sample: Dict[str, Any], canonical: CanonicalType) -> str:
    return runtime.flatten_to_text(sample, canonical.value)


def slugify(name: str) -> str:
    """``tatsu-lab/alpaca`` -> ``tatsu_lab_alpaca`` (safe for module / file names)."""
    if os.sep in name and os.path.exists(name):  # a local file/dir: use its name, not the absolute path
        name = os.path.splitext(os.path.basename(name.rstrip(os.sep)))[0]
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return slug or "dataset"
