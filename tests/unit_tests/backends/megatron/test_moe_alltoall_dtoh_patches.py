###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Only ``moe_patches/moe_alltoall_dtoh_patches.py`` registers the MoE all-to-all D2H patch id.

The registry keeps the last patch registered under an id, so a second module with the same id decides which
``_maybe_dtoh_and_synchronize`` is installed by import order alone. The modules' sources are read, not imported,
so no module or registry state is touched.
"""

import ast
from pathlib import Path

PATCH_ID = "megatron.moe_alltoall_dtoh_turbo_grouped_gemm"
PATCHES_DIR = Path(__file__).resolve().parents[4] / "primus" / "backends" / "megatron" / "patches"
OWNER = PATCHES_DIR / "moe_patches" / "moe_alltoall_dtoh_patches.py"


def _registered_ids(source: str) -> set:
    """The patch ids a module passes to ``register_patch``, as a string or a module-level string constant."""
    tree = ast.parse(source)
    constants = {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    ids = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and node.args):
            continue
        func = node.func
        name = (
            func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        )
        if name != "register_patch":
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            ids.add(arg.value)
        elif isinstance(arg, ast.Name) and arg.id in constants:
            ids.add(constants[arg.id])
    return ids


def test_registered_ids_reads_literals_and_constants():
    assert _registered_ids('@register_patch("a.b")\ndef f(ctx): pass') == {"a.b"}
    assert _registered_ids('K = "a.c"\n@register_patch(K, backend="megatron")\ndef f(ctx): pass') == {"a.c"}


def test_one_module_registers_the_patch_id():
    owners = sorted(
        path
        for path in PATCHES_DIR.rglob("*.py")
        if PATCH_ID in _registered_ids(path.read_text(encoding="utf-8"))
    )
    assert owners == [OWNER]
