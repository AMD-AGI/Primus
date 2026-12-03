###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Step 1 - inspect a Hugging Face dataset (or a local json/jsonl) without a full download."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

DEFAULT_SAMPLE_ROWS = 200


@dataclass
class DatasetProfile:
    dataset: str
    config: Optional[str]
    split: str
    source: str  # "hub" | "local"
    rows: List[Dict[str, Any]]
    columns: Dict[str, str] = field(default_factory=dict)  # column -> observed type signature
    available_configs: List[str] = field(default_factory=list)
    available_splits: List[str] = field(default_factory=list)
    num_rows: Optional[int] = None
    license: Optional[str] = None
    gated: Optional[bool] = None
    tags: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def summary(self, max_rows: int = 2, max_chars: int = 300) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "config": self.config,
            "split": self.split,
            "source": self.source,
            "num_rows": self.num_rows,
            "license": self.license,
            "gated": self.gated,
            "available_configs": self.available_configs[:20],
            "available_splits": self.available_splits,
            "columns": self.columns,
            "sample_rows": [truncate(r, max_chars) for r in self.rows[:max_rows]],
            "notes": self.notes,
        }


def jsonable(value: Any) -> Any:
    """Make a dataset row JSON-serializable (PIL images, bytes, numpy scalars, ...)."""
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


def truncate(value: Any, max_chars: int) -> Any:
    if isinstance(value, str):
        return (
            value if len(value) <= max_chars else value[:max_chars] + f"...[+{len(value) - max_chars} chars]"
        )
    if isinstance(value, list):
        return [truncate(v, max_chars) for v in value]
    if isinstance(value, dict):
        return {k: truncate(v, max_chars) for k, v in value.items()}
    return value


def type_signature(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, list):
        inner = sorted({type_signature(v) for v in value[:5]}) or ["empty"]
        return f"list[{'|'.join(inner)}]"
    if isinstance(value, dict):
        return "dict{" + ",".join(sorted(value.keys())[:8]) + "}"
    return type(value).__name__


def observe_columns(rows: List[Dict[str, Any]]) -> Dict[str, str]:
    columns: Dict[str, set] = {}
    for row in rows:
        for key, value in row.items():
            columns.setdefault(key, set()).add(type_signature(value))
    return {k: "|".join(sorted(v)) for k, v in columns.items()}


def _is_local(dataset: str) -> bool:
    return os.path.exists(dataset)


def _local_files(path: str) -> List[str]:
    if os.path.isdir(path):
        files = []
        for pattern in ("*.jsonl", "*.json", "*.jsonl.gz", "*.json.gz"):
            files.extend(sorted(glob.glob(os.path.join(path, "**", pattern), recursive=True)))
        return files
    return [path]


def _iter_local(path: str) -> Iterator[Dict[str, Any]]:
    import gzip

    for file in _local_files(path):
        opener = gzip.open if file.endswith(".gz") else open
        with opener(file, "rt", encoding="utf-8") as handle:
            head = handle.read(1)
            handle.seek(0)
            if head == "[":
                for row in json.load(handle):
                    yield row
            else:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield json.loads(line)


def iter_rows(
    dataset: str, config: Optional[str] = None, split: str = "train", limit: Optional[int] = None
) -> Iterator[Dict[str, Any]]:
    """Stream rows from a local file or the Hub (never materializes the whole split)."""
    count = 0
    if _is_local(dataset):
        source: Iterator[Dict[str, Any]] = _iter_local(dataset)
    else:
        from datasets import load_dataset

        source = iter(load_dataset(dataset, config, split=split, streaming=True))
    for row in source:
        yield jsonable(row)
        count += 1
        if limit is not None and count >= limit:
            return


def load_profile(
    dataset: str,
    config: Optional[str] = None,
    split: Optional[str] = None,
    n_rows: int = DEFAULT_SAMPLE_ROWS,
) -> DatasetProfile:
    """Collect schema, a row sample and Hub metadata for ``dataset``."""
    if _is_local(dataset):
        rows = list(iter_rows(dataset, limit=n_rows))
        return DatasetProfile(
            dataset=dataset,
            config=None,
            split=split or "train",
            source="local",
            rows=rows,
            columns=observe_columns(rows),
            notes=["Local dataset: Hub metadata (license, splits) not available."],
        )

    notes: List[str] = []
    license_, gated, tags = None, None, []
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(dataset)
        card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
        card = card.to_dict() if hasattr(card, "to_dict") else dict(card)
        license_ = card.get("license")
        if isinstance(license_, list):
            license_ = ",".join(license_)
        gated = bool(getattr(info, "gated", False))
        tags = list(getattr(info, "tags", []) or [])
        if gated:
            notes.append("Dataset is gated: accept terms on the Hub and set HF_TOKEN before training.")
    except Exception as exc:  # network / auth / missing - metadata is best-effort
        notes.append(f"Could not read Hub metadata: {type(exc).__name__}: {exc}")

    from datasets import get_dataset_config_names, get_dataset_split_names

    configs: List[str] = []
    try:
        configs = list(get_dataset_config_names(dataset))
    except Exception as exc:
        notes.append(f"Could not list configs: {type(exc).__name__}: {exc}")
    if config is None and len(configs) > 1 and configs[0] != "default":
        config = configs[0]
        notes.append(
            f"Dataset has {len(configs)} configs; using '{config}'. Pass --config to choose another."
        )

    splits: List[str] = []
    try:
        splits = list(get_dataset_split_names(dataset, config))
    except Exception as exc:
        notes.append(f"Could not list splits: {type(exc).__name__}: {exc}")
    chosen = split or ("train" if (not splits or "train" in splits) else splits[0])
    if split is None and splits and "train" not in splits:
        notes.append(f"No 'train' split; using '{chosen}'. Set sft_dataset_split / split accordingly.")

    num_rows = None
    try:
        from datasets import load_dataset_builder

        split_info = load_dataset_builder(dataset, config).info.splits
        if split_info and chosen in split_info:
            num_rows = split_info[chosen].num_examples
    except Exception:
        pass

    try:
        rows = list(iter_rows(dataset, config, chosen, limit=n_rows))
    except Exception as exc:
        hint = ""
        if isinstance(exc, (IsADirectoryError, PermissionError)):
            hint = " (the Hugging Face cache/token path is not usable; try HF_HOME=<writable dir>)"
        raise RuntimeError(
            f"Failed to stream '{dataset}' (config={config}, split={chosen}): {type(exc).__name__}: {exc}{hint}"
        ) from exc
    if not rows:
        raise RuntimeError(f"Dataset '{dataset}' split '{chosen}' returned no rows.")

    return DatasetProfile(
        dataset=dataset,
        config=config,
        split=chosen,
        source="hub",
        rows=rows,
        columns=observe_columns(rows),
        available_configs=configs,
        available_splits=splits,
        num_rows=num_rows,
        license=license_,
        gated=gated,
        tags=tags,
        notes=notes,
    )
