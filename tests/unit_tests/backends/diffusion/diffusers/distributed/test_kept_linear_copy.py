###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The two copies of the kept linear stay the same op. ``distributed/kept_linear.py`` (this backend,
``primus_diffusion::kept_linear``) is a copy of ``primus/backends/automodel/models/wan/kept_linear.py``
(``primus_automodel::kept_linear``), so that this backend does not import the AutoModel package. Nothing else ties the
two together: a fix to the backward or the autocast cast in one copy would leave the other one behind, and selective
AC would keep outputs of an op that no longer computes what the other backend's op does.

The test compares the sources, not the imported modules: reading them registers no op and imports no AutoModel
package. Every function, assignment and registration that both files define must have the same syntax tree once
docstrings are left out and the namespace of the op is read as one name. What only one copy has is not compared: the
imports (a name the shared code uses could be imported from elsewhere in one copy), module-level names that only one file
binds (``logger``, or a name that shadows one the shared code uses), and the AutoModel file's routing of linears, which
this backend's ``selective_ac.route_linears`` does instead."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
DIFFUSERS_COPY = ROOT / "primus/backends/diffusion/diffusers/distributed/kept_linear.py"
AUTOMODEL_COPY = ROOT / "primus/backends/automodel/models/wan/kept_linear.py"

#: the op's namespace in each copy: the only text in the shared code that may differ
NAMESPACES = ("primus_diffusion", "primus_automodel")
#: what both copies define, so a rename in one of them cannot drop a function out of the comparison
SHARED = {
    ("def", "_linear"),
    ("def", "kept_linear"),
    ("def", "_kept_linear_fake"),
    ("def", "_setup_context"),
    ("def", "_backward"),
    ("def", "_autocast"),
    ("assign", "KEPT_LINEAR_OPS"),
    ("call", "kept_linear.register_autograd"),
}


class _SameNamespace(ast.NodeTransformer):
    """Reads the namespace in a string as one name, and drops docstrings."""

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            value = node.value
            for namespace in NAMESPACES:
                value = value.replace(namespace, "<namespace>")
            node = ast.copy_location(ast.Constant(value), node)
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
        ):
            if isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
        return node


def _statements(source):
    """``{(kind, name): syntax tree}`` of the module-level functions, assignments and calls of a source."""
    found = {}
    for node in _SameNamespace().visit(ast.parse(source)).body:
        if isinstance(node, ast.FunctionDef):
            found[("def", node.name)] = ast.dump(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found[("assign", node.targets[0].id)] = ast.dump(node.value)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            found[("call", ast.unparse(node.value.func))] = ast.dump(node.value)
    return found


def differences(source_a, source_b):
    """The shared statements the two sources do not write the same way, and the ones of ``SHARED`` one lacks."""
    a, b = _statements(source_a), _statements(source_b)
    missing = sorted(key for key in SHARED if key not in a or key not in b)
    return missing, sorted(key for key in a.keys() & b.keys() if a[key] != b[key])


def test_the_shared_code_of_the_two_kept_linear_copies_is_the_same():
    missing, different = differences(DIFFUSERS_COPY.read_text(), AUTOMODEL_COPY.read_text())
    assert not missing, f"a function both copies had is gone from one of them: {missing}"
    assert not different, f"the copies of {different} differ: change both files, or neither"


def test_the_comparison_sees_a_change_and_not_a_docstring_or_the_namespace():
    source = DIFFUSERS_COPY.read_text()
    decorator = '@torch.library.custom_op("primus_diffusion::kept_linear"'
    assert source.count("grad @ weight if need_x") == 1 and source.count(decorator) == 1
    backward = source.replace("grad @ weight if need_x", "grad @ weight.t() if need_x")
    assert differences(source, backward) == ([], [("def", "_backward")])
    cast = source.replace("x.to(dtype), weight.to(dtype)", "x, weight.to(dtype)")
    assert differences(source, cast) == ([], [("def", "_autocast")])
    same = source.replace(decorator, decorator.replace("primus_diffusion", "primus_automodel")).replace(
        "F.linear(x, weight, bias)", "F.linear(x, weight, bias)  # a comment"
    )
    assert differences(source, same) == ([], [])
    renamed = source.replace("def _autocast(", "def _autocast_dtype(")
    assert differences(source, renamed)[0] == [("def", "_autocast")]
