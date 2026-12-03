###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Load Primus' *real* Megatron SFT schema/formatters without importing Megatron.

``primus.backends.megatron.sft`` pulls in torch/Megatron from its ``__init__``,
but ``schema.py`` and ``formatters.py`` themselves are stdlib-only. We load them
straight from a repo checkout so validation exercises the exact code that will
run in training - including edits made on the agent's working branch.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PKG = "primus.backends.megatron.sft"
_CACHE: Dict[str, Dict[str, Any]] = {}


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _exec_file(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # never leave __pycache__ dirs in the user's checkout / branch
    try:
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    finally:
        sys.dont_write_bytecode = previous
    return module


def discover_formats(formatters_path: Path) -> Tuple[str, ...]:
    """Format names ``create_formatter`` accepts, read from the source (so branch edits count).

    Collects the string constants ``create_formatter`` compares its ``name`` argument with, e.g.
    ``name == "alpaca"`` and ``name in {"squad", "bridge_squad"}``.
    """
    try:
        tree = ast.parse(formatters_path.read_text(encoding="utf-8"))
        func = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "create_formatter"
        )
        names: List[str] = []
        for node in ast.walk(func):
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name):
                for const in ast.walk(node):
                    if isinstance(const, ast.Constant) and isinstance(const.value, str):
                        names.append(const.value)
        return tuple(dict.fromkeys(names))
    except Exception:
        return ("alpaca", "chatml", "messages", "squad")


def load_sft_api(repo_root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Return ``{"SFTSample", "create_formatter", "supported_formats"}`` or ``None``."""
    root = Path(repo_root) if repo_root else default_repo_root()
    sft_dir = root / "primus" / "backends" / "megatron" / "sft"
    schema_path, formatters_path = sft_dir / "schema.py", sft_dir / "formatters.py"
    if not (schema_path.is_file() and formatters_path.is_file()):
        return None
    # Keyed on mtimes so edits made on the agent's branch are re-loaded, never served stale.
    key = f"{root.resolve()}:{schema_path.stat().st_mtime_ns}:{formatters_path.stat().st_mtime_ns}"
    if key in _CACHE:
        return _CACHE[key]

    saved = {k: sys.modules.get(k) for k in (f"{_PKG}.schema", f"{_PKG}.formatters")}
    stubs = []
    parts = _PKG.split(".")
    for i in range(1, len(parts) + 1):
        pkg = ".".join(parts[:i])
        if pkg not in sys.modules:
            stub = types.ModuleType(pkg)
            stub.__path__ = []  # type: ignore[attr-defined]
            sys.modules[pkg] = stub
            stubs.append(pkg)
    try:
        schema = _exec_file(f"{_PKG}.schema", schema_path)
        formatters = _exec_file(f"{_PKG}.formatters", formatters_path)
        api = {
            "SFTSample": schema.SFTSample,
            "create_formatter": formatters.create_formatter,
            "supported_formats": discover_formats(formatters_path),
            "root": str(root),
            "key": key,
        }
    except Exception:
        return None
    finally:
        for name in (f"{_PKG}.schema", f"{_PKG}.formatters"):
            if saved[name] is not None:
                sys.modules[name] = saved[name]  # type: ignore[assignment]
            else:
                sys.modules.pop(name, None)
        for pkg in reversed(stubs):
            sys.modules.pop(pkg, None)
    _CACHE[key] = api
    return api


def existing_formats(repo_root: Optional[Path] = None) -> Optional[Tuple[str, ...]]:
    """Conversation formats the Primus checkout's ``create_formatter`` accepts, or ``None`` if unreadable."""
    api = load_sft_api(repo_root)
    return tuple(api["supported_formats"]) if api else None
