###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Whether a diffusers function is the code a Primus forward copies.

A forward that copies a diffusers function stands in for it only while that function's code is the code the copy was
written against, compared as a digest of its syntax tree without the docstring and the type annotations: a release that
only reformats it, re-annotates it or edits its comments still matches, one that changes a statement does not. A
function another patch has wrapped does not match either: standing in for it would skip the wrapper. The same digest
(and the same hash values) is used by the AutoModel backend's patches; this module copies it so that this backend does
not import that package (importing it registers the AutoModel adapter).
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from typing import Optional


def _canonical(node) -> str:
    """The syntax tree as text, leaving out empty fields: ``ast.dump`` and ``ast.unparse`` differ between
    Python versions (newer ones add fields such as ``type_params``, or parenthesize tuples otherwise)."""
    if isinstance(node, ast.AST):
        fields = (
            f"{name}={_canonical(value)}" for name, value in ast.iter_fields(node) if value not in (None, [])
        )
        return f"{type(node).__name__}({', '.join(fields)})"
    if isinstance(node, list):
        return f"[{', '.join(_canonical(value) for value in node)}]"
    return repr(node)


def digest_source(source: str) -> Optional[str]:
    """sha256 of the first function in ``source`` without its docstring and annotations; None when it does not parse."""
    try:
        function = ast.parse(textwrap.dedent(source)).body[0]
    except (SyntaxError, IndexError):
        return None
    function.returns = None
    arguments = function.args
    for argument in (
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        arguments.vararg,
        arguments.kwarg,
    ):
        if argument is not None:
            argument.annotation = None
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        function.body = body[1:]
    return hashlib.sha256(_canonical(function).encode()).hexdigest()


def digest(fn) -> Optional[str]:
    """sha256 of ``fn``'s code without its docstring and annotations; None for a wrapped function or one whose
    source cannot be read."""
    if getattr(fn, "__wrapped__", None) is not None:
        return None
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        return None
    return digest_source(source)


def require(key: str, name: str, fn, expected: str, versions: str) -> None:
    """Raise ``ValueError`` naming the option ``key`` unless ``fn`` (diffusers' ``name``) is the code with digest
    ``expected``; ``versions`` names the diffusers releases the digest was taken from."""
    if digest(fn) != expected:
        raise ValueError(
            f"{key} re-implements diffusers' {name} as of diffusers {versions}; the installed one differs (another "
            f"release, or another patch wrapped or replaced it). Turn {key.rsplit('.', 1)[-1]} off, or install the "
            "pinned diffusers (requirements.txt)"
        )
